"""Export the LaMa network to ONNX with dynamic input sizes and verify it against PyTorch.

    python export/export_lama.py            # writes models/lama.onnx (+ timings and the accuracy check)
    DWM_ONNX_OUT=... python export/export_lama.py    # elsewhere (the CI build of the native edition)

Exits with status 1 when the ONNX Runtime output differs from PyTorch by more than 5e-3, so the CI can rely on it.

Why the detour: ONNX Runtime has no fast FFT (its DFT op is ~10x slower than torch's), but the 2-D real
FFT in LaMa's FourierUnit is just a linear map, rfft2(x) = Eh @ x @ Ew^H with constant DFT matrices
Eh = ch - i sh (h x h), Ew = cw - i sw (K x w), K = w // 2 + 1. Every FourierUnit works at 1/8 of the
image size, so the matrices are built once per forward from the input shape (Range / Cos / Sin ops) and
the exported graph holds only Conv / ConvTranspose / MatMul / elementwise ops with symbolic H and W.
Weights are stored float16 (the same values as the .pth) behind Cast nodes that ORT folds at load time.

The channel layout of the FourierUnit's 1x1 conv is changed from interleaved (re, im, re, im, ...) to
blocked (all re, then all im) so the graph needs no reshape with symbolic sizes; its weights and BN
parameters are permuted to match, which is exact.
"""

import glob
import math
import os
import sys
import time

import numpy as np
import torch

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PKG)

from doubao_wm import lama_model  # noqa: E402
from doubao_wm.lama import model_path  # noqa: E402

ONNX_PATH = os.environ.get("DWM_ONNX_OUT") or os.path.join(PKG, "models", "lama.onnx")
INPUT_NAMES = ["image", "mask"]


def dft_mats(h, w, device, dtype):
    """DFT matrices for an (h, w) map, ortho-normalised; h and w may be symbolic ints under torch.export.
    c holds the half-spectrum weights of irfft: 1 for DC and Nyquist, 2 otherwise."""
    K = w // 2 + 1
    wt, ht, last = (torch.tensor(v, device=device, dtype=dtype) for v in (w, h, K - 1))
    k, n, idx = (torch.arange(v, device=device, dtype=dtype) for v in (K, w, K))
    ang = 2 * math.pi * k[:, None] * n[None, :] / wt
    cw, sw = ang.cos() / torch.sqrt(wt), ang.sin() / torch.sqrt(wt)
    kh, nh = torch.arange(h, device=device, dtype=dtype), torch.arange(h, device=device, dtype=dtype)
    anh = 2 * math.pi * kh[:, None] * nh[None, :] / ht
    ch, sh = anh.cos() / torch.sqrt(ht), anh.sin() / torch.sqrt(ht)
    parity = wt - 2.0 * last                      # 0 when w is even, 1 when odd
    c = 2.0 - (idx == 0).to(dtype) - (idx == last).to(dtype) * (1.0 - parity)
    return cw, sw, ch, sh, c


# ---- PyTorch model with matrix-product Fourier units --------------------------------------------------------------
def fu_forward(self, x, mats):
    cw, sw, ch, sh, c = mats
    yr = x @ cw.transpose(-1, -2)              # FFT along w (real input): re = x cw^T, im = -x sw^T
    yi = -(x @ sw.transpose(-1, -2))
    fr = ch @ yr + sh @ yi                     # FFT along h: Eh y = (ch - i sh)(yr + i yi)
    fi = ch @ yi - sh @ yr
    f = self.relu(self.bn(self.conv_layer(torch.cat([fr, fi], dim=1))))
    fr, fi = f.chunk(2, dim=1)
    yr = ch @ fr - sh @ fi                     # inverse along h: Eh^H f = (ch + i sh)(fr + i fi)
    yi = ch @ fi + sh @ fr
    return (yr * c) @ cw - (yi * c) @ sw       # inverse along w of the half spectrum


def spectral_forward(self, x, mats):
    x = self.conv1(self.downsample(x))
    return self.conv2(x + self.fu(x, mats))


def ffc_forward(self, x, mats):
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
        out_g = out_g + self.convg2g(x_g, mats)
    return out, out_g


def ffc_bn_act_forward(self, x, mats):
    x_l, x_g = self.ffc(x, mats)
    if self.bn_l is not None:
        x_l = self.act_l(self.bn_l(x_l))
    if self.bn_g is not None:
        x_g = self.act_g(self.bn_g(x_g))
    return x_l, x_g


def resnet_forward(self, x, mats):
    l, g = self.conv2(self.conv1(x, mats), mats)
    return l + x[0], g + x[1]


def generator_forward(self, x, mats):
    for layer in self.model:
        x = layer(x, mats) if isinstance(layer, (lama_model.FFC_BN_ACT, lama_model.FFCResnetBlock)) else layer(x)
    return x


def inpainting_forward(self, img, mask):
    h, w = img.shape[-2] // 8, img.shape[-1] // 8          # every FourierUnit runs at 1/8 scale
    mats = dft_mats(h, w, img.device, img.dtype)
    pred = self.generator(torch.cat([img * (1 - mask), mask], dim=1), mats)
    return mask * pred + (1 - mask) * img


_ORIGINALS = {}


def build_export_model(weights=None):
    """The validated network with the Fourier units replaced by the matrix-product version. The forward
    patches are class-level, so call restore_forwards() once done - lama.get_model() builds plain models."""
    model = lama_model.load_weights(lama_model.build_lama(), weights or model_path())
    for fu in [m for m in model.modules() if isinstance(m, lama_model.FourierUnit)]:
        w = fu.conv_layer.weight.data
        cout, cin = w.shape[0] // 2, w.shape[1] // 2
        # out index co*2 + p -> p*cout + co, in index c*2 + p -> p*cin + c   (p: 0 = re, 1 = im)
        fu.conv_layer.weight.data = w.reshape(cout, 2, cin, 2, 1, 1).permute(1, 0, 3, 2, 4, 5) \
            .reshape(2 * cout, 2 * cin, 1, 1).contiguous()
        for name in ("weight", "bias", "running_mean", "running_var"):
            t = getattr(fu.bn, name)
            t.data = t.data.reshape(cout, 2).t().reshape(-1).contiguous()
    for cls, fn in ((lama_model.FourierUnit, fu_forward), (lama_model.SpectralTransform, spectral_forward),
                    (lama_model.FFC, ffc_forward), (lama_model.FFC_BN_ACT, ffc_bn_act_forward),
                    (lama_model.FFCResnetBlock, resnet_forward), (lama_model._Generator, generator_forward),
                    (lama_model.InpaintingModel, inpainting_forward)):
        _ORIGINALS.setdefault(cls, cls.forward)
        cls.forward = fn
    return model.eval()


def restore_forwards():
    for cls, fn in _ORIGINALS.items():
        cls.forward = fn


def run_torch(model, img, msk):
    with torch.inference_mode():
        return model(img, msk).numpy()


# ---- export --------------------------------------------------------------------------------------------------------
def export_onnx(model, H, W, path):
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    from torch.export import Dim
    from torch.onnx import export as onnx_export

    args = (torch.rand(1, 3, H, W), torch.rand(1, 1, H, W))
    h, w = Dim("h"), Dim("w")                    # the image is always a multiple of 8; Fourier units see h x w
    shapes = ({2: h * 8, 3: w * 8}, {2: h * 8, 3: w * 8})
    ep = torch.export.export(model, args, dynamic_shapes=shapes, strict=True)
    prog = onnx_export(ep, dynamo=True, input_names=INPUT_NAMES, output_names=["out"], opset_version=18)
    onnx_model = prog.model_proto
    g = onnx_model.graph
    ops = sorted({n.op_type for n in g.node})
    # float32 initialisers -> float16 + Cast (ORT folds the casts once when the session is created)
    casts, inits = [], []
    for init in g.initializer:
        arr = numpy_helper.to_array(init)
        if arr.dtype == np.float32 and arr.size > 4096:
            inits.append(numpy_helper.from_array(arr.astype(np.float16), init.name + "_h"))
            casts.append(helper.make_node("Cast", [init.name + "_h"], [init.name], to=TensorProto.FLOAT))
        else:
            inits.append(init)
    nodes = list(g.node)
    del g.node[:]
    g.node.extend(casts + nodes)
    del g.initializer[:]
    g.initializer.extend(inits)
    onnx.checker.check_model(onnx_model)
    onnx.save(onnx_model, path)
    return ops, [i.name for i in onnx_model.graph.input]


def ceil8(x):
    return x if x % 8 == 0 else (x // 8 + 1) * 8


def ort_inputs(rgb01, mask01):
    """Pad to multiples of 8 (reflect) like lama.inpaint and build the session inputs."""
    h, w = mask01.shape
    ph, pw = ceil8(h), ceil8(w)
    img = np.pad(rgb01, ((0, ph - h), (0, pw - w), (0, 0)), mode="symmetric").astype(np.float32)
    msk = np.pad((mask01 > 0).astype(np.float32), ((0, ph - h), (0, pw - w)), mode="symmetric")[None, None]
    return dict(image=img.transpose(2, 0, 1)[None].astype(np.float32), mask=msk)


if __name__ == "__main__":
    # torch's exporter prints "✅"; a Windows console with cp1252 would raise UnicodeEncodeError
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    torch.manual_seed(0)
    H, W = 328, 464
    img, msk = torch.rand(1, 3, H, W), (torch.rand(1, 1, H, W) > 0.5).float()
    # the reference must run before build_export_model(): the class-level forward patches apply to every instance
    ref = lama_model.load_weights(lama_model.build_lama(), model_path()).eval()
    orig = run_torch(ref, img, msk)
    model = build_export_model()
    mine = run_torch(model, img, msk)
    print(f"1) torch FFT model vs torch matrix-product model: max diff {np.abs(orig - mine).max():.2e}")

    import onnxruntime as ort
    t = time.time()
    ops, inputs = export_onnx(model, H, W, ONNX_PATH)
    print(f"2) exported models/lama.onnx in {time.time() - t:.0f} s: {os.path.getsize(ONNX_PATH) / 1e6:.1f} MB, inputs {inputs}\n"
          f"   ops: {ops}")
    sess = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
    feed = ort_inputs(img.numpy()[0].transpose(1, 2, 0), msk.numpy()[0, 0])
    out = sess.run(None, feed)[0]
    diff = float(np.abs(out - orig).max())
    print(f"3) ONNX Runtime vs torch: max diff {diff:.2e} (outputs in 0..1)")
    if diff > 5e-3:
        sys.exit("ONNX export check failed")

    # speed on a realistic crop, several runs each; then the whole pipeline on a real sample
    for name, fn in (("torch", lambda: run_torch(model, img, msk)), ("onnxruntime", lambda: sess.run(None, feed))):
        fn()
        t = time.time()
        for _ in range(5):
            fn()
        print(f"4) {name:12s} {(time.time() - t) / 5 * 1000:6.0f} ms per {H}x{W} crop  "
              f"(threads: torch {torch.get_num_threads()}, ort intra-op {sess.get_session_options().intra_op_num_threads or 'auto'})")

    # the whole pipeline on real samples (when they sit next to the package): ORT backend vs torch backend,
    # pixel difference of the saved results
    samples = sorted(glob.glob(os.path.join(os.path.dirname(PKG), "微信图片_*")))
    if samples:
        from doubao_wm import lama, pipeline
        from PIL import Image
        restore_forwards()          # plain models again, so lama.get_model() passes its integrity check
        torch_inpaint = lama.inpaint
        ort_inpaint = lambda rgb01, mask01, device="auto", log=print: np.clip(   # noqa: E731
            sess.run(None, ort_inputs(rgb01, mask01))[0][0].transpose(1, 2, 0)[:mask01.shape[0], :mask01.shape[1]], 0, 1).astype(np.float32)
        os.makedirs("/tmp/dwm-onnx", exist_ok=True)
        for s in samples:
            name = os.path.basename(s)
            lama.inpaint, t = torch_inpaint, time.time()
            pipeline.process_file(s, f"/tmp/dwm-onnx/torch-{name}", log=lambda m: None)
            t_torch = time.time() - t
            lama.inpaint, t = ort_inpaint, time.time()
            pipeline.process_file(s, f"/tmp/dwm-onnx/ort-{name}", log=lambda m: None)
            t_ort = time.time() - t
            a = np.asarray(Image.open(f"/tmp/dwm-onnx/torch-{name}").convert("RGB")).astype(int)
            b = np.asarray(Image.open(f"/tmp/dwm-onnx/ort-{name}").convert("RGB")).astype(int)
            d = np.abs(a - b)
            print(f"5) {name}: pipeline torch {t_torch:.2f} s vs ORT {t_ort:.2f} s | result max diff {d.max()} level(s), "
                  f"{(d.max(axis=2) > 0).mean() * 100:.2f}% px")
