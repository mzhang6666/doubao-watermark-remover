"""LaMa inpainting with the plain-PyTorch network in lama_model.py - the same big-lama weights the ComfyUI
workflow uses. (The original `big-lama.pt` is a TorchScript archive, and PyTorch 2.16 removed `torch.jit.load`;
the weights were extracted once into `models/big-lama-weights.pth`, conv weights stored in float16 to halve
the file size - the output differs from the float32 model by at most 1/255.)"""

import hashlib
import os
import sys
import urllib.request

import numpy as np
import torch
import torch.nn.functional as F

from . import lama_model
from .paths import resource_root, user_root

ROOT = user_root()                      # error.log etc.
MODEL_DIR = os.environ.get("DOUBAO_WM_MODEL_DIR") or os.path.join(resource_root(), "models")
MODEL_NAME = "big-lama-weights.pth"
# fallback only: the TorchScript original, convertible on PyTorch < 2.16 (no public copy of the .pth exists)
TORCHSCRIPT_URLS = (
    "https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt",
    "https://hf-mirror.com/1038lab/Lama/resolve/main/big-lama.pt",
)
TORCHSCRIPT_SHA256 = "344c77bbcb158f17dd143070d1e789f38a66c04202311ae3a258ef66667a9ea9"
# integrity check: output statistics of the validated model on a fixed small input (the same on PyTorch
# 2.12 / 2.16 and with 1 or 12 threads; the tolerances leave room for other CPUs, while a damaged or
# mismatched weight file is off by orders of magnitude more)
_TEST_MEAN, _TEST_SUM = 0.5173863, 1986.763

_model = None
_model_device = None


def model_path():
    return os.path.join(MODEL_DIR, MODEL_NAME)


def _test_input():
    g = torch.Generator().manual_seed(1234)
    img = torch.rand(1, 3, 32, 40, generator=g)
    msk = (torch.rand(1, 1, 32, 40, generator=g) > 0.5).float()
    return img, msk


def verify(model):
    """True when the model reproduces the reference statistics (weights intact, right architecture)."""
    img, msk = _test_input()
    with torch.inference_mode():
        out = model(img, msk)[0].float().cpu().numpy()
    return abs(float(out.mean()) - _TEST_MEAN) < 1e-3 and abs(float(out.sum()) - _TEST_SUM) < 0.5


def _download(url, dst, log):
    part = dst + ".part"
    with urllib.request.urlopen(url, timeout=30) as r, open(part, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = shown = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if done - shown >= 40e6:
                shown = done
                log(f"  {done / 1e6:.0f} MB" + (f" / {total / 1e6:.0f} MB" if total else ""))
    os.replace(part, dst)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def convert_torchscript(src, dst, log=print):
    """Extract the weight tensors of the original `big-lama.pt` into a plain checkpoint.
    Needs torch.jit.load, i.e. PyTorch < 2.16."""
    if not hasattr(torch.jit, "load"):
        raise RuntimeError("converting big-lama.pt needs PyTorch < 2.16 (torch.jit.load was removed later)")
    if _sha256(src) != TORCHSCRIPT_SHA256:
        raise RuntimeError(f"{src} is not the expected big-lama.pt")
    log("converting the TorchScript archive to plain weights ...")
    with open(src, "rb") as f:
        sd = {k: v.detach().clone() for k, v in torch.jit.load(f, map_location="cpu").state_dict().items()}
    model = lama_model.build_lama()
    model.load_state_dict(sd, strict=True)
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    torch.save(lama_model.to_half(sd), dst)       # same float16 storage as the shipped file
    return dst


def _fetch_and_convert(dst, log):
    if not hasattr(torch.jit, "load"):
        raise RuntimeError("PyTorch >= 2.16 cannot convert the original TorchScript file")
    tmp = dst + ".torchscript"
    try:
        for url in TORCHSCRIPT_URLS:
            try:
                log(f"downloading big-lama.pt from {url.split('/')[2]} ...")
                _download(url, tmp, log)
                break
            except Exception as e:  # noqa: BLE001 - next mirror
                log(f"  failed ({e})")
        else:
            raise RuntimeError("download failed")
        convert_torchscript(tmp, dst, log)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def ensure_model(log=print):
    """Make sure the weight file is present (it ships with the package)."""
    path = model_path()
    if os.path.exists(path):
        return path
    try:
        _fetch_and_convert(path, log)
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"LaMa weights missing and could not be fetched ({e}). "
                           f"Please copy {MODEL_NAME} from the full package into {MODEL_DIR}.") from e
    return path


def resolve_device(device="auto"):
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        return "cpu"
    return device


def get_model(device="auto", log=print):
    """Load (once), verify and return (model, device). LaMa is fast on CPU."""
    global _model, _model_device
    dev = resolve_device(device)
    if _model is None or _model_device != dev:
        path = ensure_model(log)
        model = lama_model.load_weights(lama_model.build_lama(), path).to(dev)
        if dev != "cpu":                       # the reference numbers are CPU ones; verify before moving
            model = model.to("cpu")
            if not verify(model):
                raise RuntimeError(f"{MODEL_NAME} is damaged, please copy it again from the full package")
            model = model.to(dev)
        elif not verify(model):
            raise RuntimeError(f"{MODEL_NAME} is damaged, please copy it again from the full package")
        _model, _model_device = model, dev
    return _model, _model_device


def _ceil_modulo(x, mod):
    return x if x % mod == 0 else (x // mod + 1) * mod


def inpaint(rgb01, mask01, device="auto", log=print):
    """rgb01: float32 [H,W,3] in 0..1; mask01: float32 [H,W] (1 = repaint). Returns float32 [H,W,3] in 0..1."""
    model, dev = get_model(device, log)
    h, w = mask01.shape
    img = torch.from_numpy(np.ascontiguousarray(rgb01.transpose(2, 0, 1))).unsqueeze(0)
    msk = torch.from_numpy(((mask01 > 0) * 1.0).astype(np.float32)).unsqueeze(0).unsqueeze(0)
    # pad to a multiple of 8 with reflected borders (same as the ComfyUI node)
    img = F.pad(img, (0, _ceil_modulo(w, 8) - w, 0, _ceil_modulo(h, 8) - h), mode="reflect").to(dev)
    msk = F.pad(msk, (0, _ceil_modulo(w, 8) - w, 0, _ceil_modulo(h, 8) - h), mode="reflect").to(dev)
    with torch.inference_mode():
        res = model(img, msk)
    res = res[0].permute(1, 2, 0).detach().float().cpu().numpy()[:h, :w]
    return np.clip(res, 0.0, 1.0).astype(np.float32)


def warmup(device="auto", log=print):
    """Load the model once so the first real image does not wait for it."""
    get_model(device, log)
    return _model_device


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if len(sys.argv) >= 3 and sys.argv[1] == "--convert":
        convert_torchscript(sys.argv[2], model_path())
        print("converted ->", model_path(), "| verify:", verify(lama_model.load_weights(lama_model.build_lama(), model_path())))
        sys.exit(0)
    dev = warmup()
    out = inpaint(np.full((32, 36, 3), 0.5, np.float32), np.pad(np.ones((12, 16), np.float32), 10))
    print(f"model ok: {model_path()}  ({'CUDA' if dev == 'cuda' else 'CPU'}, test output {out.shape}, range {out.min():.2f}-{out.max():.2f})")
