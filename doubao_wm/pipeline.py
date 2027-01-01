"""The removal pipeline: detect → crop with context → LaMa → feathered composite, the same geometry as the
ComfyUI workflow (MaskBoundingBox+ padding 128 / blur 8 → LaMaInpaint → ImageCompositeMasked), plus file I/O."""

import os
import time

import cv2
import numpy as np
from PIL import Image, ImageOps

from . import detect, lama

PAD = 12          # the mask grows this many px around the detected box
CROP_PAD = 128    # context kept around the mask for LaMa
BLUR = 9          # MaskBoundingBox+ blur=8 -> torchvision gaussian_blur kernel 9 (even sizes are bumped to odd)
SIGMA = 0.3 * ((BLUR - 1) * 0.5 - 1) + 0.8   # torchvision's default sigma for that kernel -> 1.7
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")
OUT_DIRNAME = "去水印"


def is_image(path):
    return os.path.splitext(path)[1].lower() in IMAGE_EXTS


def remove_watermark(rgb_u8, threshold=0.4, fallback=True, device="auto", log=print, box=None):
    """rgb_u8: [H,W,3] uint8; box: optional (x, y, w, h) manual override, skipping detection.
    Returns (out_u8, info); only the watermark neighbourhood changes."""
    h, w = rgb_u8.shape[:2]
    if box:
        x, y, bw, bh = box
        found = {"x": max(0, int(x)), "y": max(0, int(y)), "w": int(bw), "h": int(bh), "found": True,
                 "manual": True, "score": None}
    else:
        found = detect.find_watermark(rgb_u8, threshold, fallback)
    mask = detect.rect_mask(h, w, found, PAD)
    soft = cv2.GaussianBlur(mask, (BLUR, BLUR), SIGMA)        # feathered edge used for the composite
    ys, xs = np.where(soft > 0)
    x1, y1 = max(0, int(xs.min()) - CROP_PAD), max(0, int(ys.min()) - CROP_PAD)
    x2, y2 = min(w, int(xs.max()) + 1 + CROP_PAD), min(h, int(ys.max()) + 1 + CROP_PAD)
    crop = rgb_u8[y1:y2, x1:x2].astype(np.float32) / 255.0
    a = soft[y1:y2, x1:x2][..., None]
    res = lama.inpaint(crop, soft[y1:y2, x1:x2], device, log)
    out = rgb_u8.copy()
    # truncate like ComfyUI's float->uint8 conversion, so results are comparable pixel for pixel
    out[y1:y2, x1:x2] = np.clip((crop * (1 - a) + res * a) * 255.0, 0, 255).astype(np.uint8)
    return out, {"box": found, "crop": (x1, y1, x2 - x1, y2 - y1)}


def load_image(path):
    im = ImageOps.exif_transpose(Image.open(path))
    return im.convert("RGB"), im.info.get("icc_profile")


def save_image(img, icc, dst, quality=95):
    """Save in the format the destination extension says (JPEG / WebP at high quality so the rest of the
    photo is barely touched; BMP / TIFF inputs become PNG)."""
    ext = os.path.splitext(dst)[1].lower()
    kwargs = {"icc_profile": icc} if icc else {}
    if ext in (".jpg", ".jpeg"):
        kwargs.update(quality=int(quality), subsampling=0)
    elif ext == ".webp":
        kwargs.update(quality=int(quality), method=4)
    elif ext != ".png":
        dst = os.path.splitext(dst)[0] + ".png"
    img.save(dst, **kwargs)
    return dst


def process_file(src, dst, threshold=0.4, fallback=True, device="auto", log=print, box=None, quality=95):
    """Run the pipeline on one file. Raises on I/O or model errors (caller reports and continues)."""
    t = time.time()
    pil, icc = load_image(src)
    out, info = remove_watermark(np.asarray(pil), threshold, fallback, device, log, box)
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    info["dst"] = save_image(Image.fromarray(out), icc, dst, quality)
    info.update(src=src, seconds=time.time() - t, size=pil.size)
    return info


def output_path(src, cfg):
    """Destination for a result under the settings dict (see settings.DEFAULTS); None when it exists and
    on_exist is `skip`."""
    d = cfg["output_dir"] if cfg["output_mode"] == "custom" and cfg["output_dir"] else \
        os.path.join(os.path.dirname(os.path.abspath(src)), OUT_DIRNAME)
    stem, ext = os.path.splitext(os.path.basename(src))
    if cfg["naming"] == "suffix":
        stem += cfg.get("suffix") or "_去水印"
    fmt = cfg["format"]
    if fmt in ("png", "jpg"):
        ext = "." + fmt
    elif ext.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
        ext = ".png"
    dst = os.path.join(d, stem + ext)
    if os.path.exists(dst):
        if cfg["on_exist"] == "skip":
            return None
        if cfg["on_exist"] == "number":
            n = 2
            while os.path.exists(os.path.join(d, f"{stem}_{n}{ext}")):
                n += 1
            dst = os.path.join(d, f"{stem}_{n}{ext}")
    return dst


def describe(info):
    b = info["box"]
    if b.get("manual"):
        return f"手动框选  位置=({b['x']},{b['y']})  大小={b['w']}x{b['h']}  {info['seconds']:.1f}s"
    if b["found"]:
        return (f"已去除  score={b['score']:.2f}  位置=({b['x']},{b['y']})  大小={b['w']}x{b['h']}  "
                f"{info['seconds']:.1f}s")
    return f"未检测到水印，按右下角默认位置处理（score={b['score']:.2f}）  {info['seconds']:.1f}s"


def default_output(src):
    return os.path.join(os.path.dirname(os.path.abspath(src)), OUT_DIRNAME, os.path.basename(src))


def collect_inputs(paths, recursive=False, log=print):
    """Files as given; folders -> the images directly inside (or below with recursive). Outputs of a previous
    run (`去水印` sub-folders) are skipped."""
    files, seen = [], set()
    for p in paths:
        if os.path.isdir(p):
            for root, dirs, names in os.walk(p):
                if os.path.basename(root) == OUT_DIRNAME:
                    dirs[:] = []
                    continue
                for n in sorted(names):
                    f = os.path.normpath(os.path.join(root, n))
                    if is_image(f) and f not in seen:
                        seen.add(f)
                        files.append(f)
                if not recursive:
                    break
        elif os.path.isfile(p):
            f = os.path.normpath(p)
            if f not in seen:
                seen.add(f)
                files.append(f)
        else:
            log(f"跳过（找不到）：{p}")
    return files
