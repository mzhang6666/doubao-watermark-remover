"""LaMa inpainting network (big-lama) in plain PyTorch.

The same architecture as the original `big-lama.pt` TorchScript archive (FFC ResNet generator of
advimman/lama, MIT licence), rebuilt as ordinary modules so the weights load with `load_state_dict` and run
on any PyTorch version - `torch.jit.load` was removed in PyTorch 2.16. Parameter names match the archive."""

import torch
import torch.nn as nn


class FourierUnit(nn.Module):
    """1x1 convolution in the 2-D Fourier domain (a quarter of the channels in, see SpectralTransform)."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        # real and imaginary parts are stacked into the channel axis, hence the x2
        self.conv_layer = nn.Conv2d(in_channels * 2, out_channels * 2, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels * 2)
        self.relu = nn.ReLU(True)

    def forward(self, x):
        b, _, h, w = x.shape
        f = torch.fft.rfftn(x, s=(h, w), dim=(2, 3), norm="ortho")
        f = torch.stack((f.real, f.imag), -1).permute(0, 1, 4, 2, 3).contiguous()   # (b, c, 2, h, w/2+1)
        f = self.relu(self.bn(self.conv_layer(f.view(b, -1, h, w // 2 + 1))))
        f = f.view(b, -1, 2, h, w // 2 + 1).permute(0, 1, 3, 4, 2).contiguous()      # (b, c, h, w/2+1, 2)
        f = torch.complex(f[..., 0], f[..., 1])
        return torch.fft.irfftn(f, s=(h, w), dim=(2, 3), norm="ortho")


class SpectralTransform(nn.Module):
    """Global (frequency) branch: 1x1 conv -> FourierUnit -> 1x1 conv."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.downsample = nn.Identity()
        self.conv1 = nn.Sequential(nn.Conv2d(in_channels, out_channels // 2, kernel_size=1, bias=False),
                                   nn.BatchNorm2d(out_channels // 2), nn.ReLU(True))
        self.fu = FourierUnit(out_channels // 2, out_channels // 2)
        self.conv2 = nn.Conv2d(out_channels // 2, out_channels, kernel_size=1, bias=False)

    def forward(self, x):
        x = self.conv1(self.downsample(x))
        return self.conv2(x + self.fu(x))


class FFC(nn.Module):
    """Fast Fourier Convolution: mixes a local branch (l) and a global branch (g). Conolutions with padding
    use reflected borders (the generator's padding_type='reflect')."""

    def __init__(self, in_l, in_g, out_l, out_g, kernel_size, stride=1, padding=0, partial=True):
        super().__init__()
        mode = "reflect" if padding else "zeros"
        self.convl2l = nn.Conv2d(in_l, out_l, kernel_size, stride, padding, bias=False, padding_mode=mode) if in_l and out_l else None
        self.convl2g = nn.Conv2d(in_l, out_g, kernel_size, stride, padding, bias=False, padding_mode=mode) if in_l and out_g and partial else None
        self.convg2l = nn.Conv2d(in_g, out_l, kernel_size, stride, padding, bias=False, padding_mode=mode) if in_g and out_l and partial else None
        self.convg2g = SpectralTransform(in_g, out_g) if in_g and out_g else None

    def forward(self, x):
        x_l, x_g = x if isinstance(x, tuple) else (x, None)
        out = 0
        if self.convl2l is not None:
            out = out + self.convl2l(x_l)
        if self.convg2l is not None:
            out = out + self.convg2l(x_g)
        out_g = 0
        if self.convl2g is not None:
            out_g = out_g + self.convl2g(x_l)
        if self.convg2g is not None:
            out_g = out_g + self.convg2g(x_g)
        return out, out_g


class FFC_BN_ACT(nn.Module):
    def __init__(self, in_l, in_g, out_l, out_g, kernel_size, stride=1, padding=0, partial=True):
        super().__init__()
        self.ffc = FFC(in_l, in_g, out_l, out_g, kernel_size, stride, padding, partial)
        self.bn_l = nn.BatchNorm2d(out_l) if out_l else None
        self.bn_g = nn.BatchNorm2d(out_g) if out_g else None
        self.act_l = nn.ReLU(True) if out_l else None
        self.act_g = nn.ReLU(True) if out_g else None

    def forward(self, x):
        x_l, x_g = self.ffc(x)
        if self.bn_l is not None:
            x_l = self.act_l(self.bn_l(x_l))
        if self.bn_g is not None:
            x_g = self.act_g(self.bn_g(x_g))
        return x_l, x_g


class FFCResnetBlock(nn.Module):
    def __init__(self, l, g):
        super().__init__()
        self.conv1 = FFC_BN_ACT(l, g, l, g, kernel_size=3, padding=1)
        self.conv2 = FFC_BN_ACT(l, g, l, g, kernel_size=3, padding=1)

    def forward(self, x):
        x_l, x_g = x
        l, g = self.conv2(self.conv1((x_l, x_g)))
        return l + x_l, g + x_g


class ConcatTupleLayer(nn.Module):
    def forward(self, x):
        return torch.cat(x, dim=1)


def build_lama():
    """big-lama: 4 inputs (masked RGB + mask), ngf 64, 3 downsampling steps, 18 residual blocks with a
    1/4 local + 3/4 global channel split, transposed-conv upsampling, sigmoid output."""
    model = [
        nn.ReflectionPad2d(3),
        FFC_BN_ACT(4, 0, 64, 0, kernel_size=7),
        FFC_BN_ACT(64, 0, 128, 0, kernel_size=3, stride=2, padding=1),
        FFC_BN_ACT(128, 0, 256, 0, kernel_size=3, stride=2, padding=1),
        FFC_BN_ACT(256, 0, 128, 384, kernel_size=3, stride=2, padding=1),
    ]
    model += [FFCResnetBlock(128, 384) for _ in range(18)]
    model += [ConcatTupleLayer()]
    for cin, cout in ((512, 256), (256, 128), (128, 64)):
        model += [nn.ConvTranspose2d(cin, cout, kernel_size=3, stride=2, padding=1, output_padding=1, bias=True),
                  nn.BatchNorm2d(cout), nn.ReLU(True)]
    model += [nn.ReflectionPad2d(3), nn.Conv2d(64, 3, kernel_size=7, bias=True), nn.Sigmoid()]
    return InpaintingModel(_Generator(model))


class _Generator(nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


class InpaintingModel(nn.Module):
    """The archive's training wrapper: predicts only inside the mask, keeps the image elsewhere."""

    def __init__(self, generator):
        super().__init__()
        self.generator = generator

    def forward(self, img, mask):
        masked = img * (1 - mask)
        pred = self.generator(torch.cat([masked, mask], dim=1))
        return mask * pred + (1 - mask) * img


def to_half(sd):
    """Store conv / linear weights in float16 (half the file size, at most 1/255 difference in the output);
    1-D tensors (BN affine + running stats, biases) keep full precision."""
    return {k: (v.half() if v.ndim >= 2 and v.dtype.is_floating_point else v.clone()) for k, v in sd.items()}


def load_weights(model, path):
    sd = torch.load(path, map_location="cpu", weights_only=True)
    sd = {k: (v.float() if v.dtype == torch.float16 else v) for k, v in sd.items()}   # compute in fp32
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model
