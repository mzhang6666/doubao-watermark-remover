"""Detector for the "豆包 AI生成" watermark: normalized cross-correlation of a local-contrast map against the
fixed glyph template cut from a real Doubao export (any position, any scale; numpy + opencv only).

Ported from the ComfyUI node `doubao_watermark_detect` so results match the workflow's detection stage."""

import os

import cv2
import numpy as np

from .paths import resource_root

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE_PATH = os.path.join(resource_root(), "assets", "doubao_wm_template.png")

HP_SIGMA = 4.0                       # Gaussian sigma of the local-contrast (high-pass) map
REF_WIDTH = 1330                     # reference image width the template was cut from
WM_W, WM_H = 206, 45                 # watermark size at reference scale
MARGIN_RIGHT, MARGIN_BOTTOM = 30, 27  # standard Doubao corner margins at reference scale

_template_cache = None


def _template():
    global _template_cache
    if _template_cache is None:
        # imdecode instead of imread: cv2.imread cannot open non-ASCII paths on Windows
        t = cv2.imdecode(np.fromfile(TEMPLATE_PATH, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if t is None:
            raise RuntimeError(f"template missing: {TEMPLATE_PATH}")
        _template_cache = t.astype(np.float32) / 255.0
    return _template_cache


def _highpass(gray, sigma):
    return gray - cv2.GaussianBlur(gray, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)


def auto_scale_range(width):
    """Doubao scales the watermark with the image, so centre the search range on width/1330 and keep a margin.
    Returns the workflow's default 0.5–2.0 for 1330 px wide images."""
    s = width / REF_WIDTH
    return max(0.2, min(0.5, s * 0.85)), min(4.0, max(2.0, s * 1.15))


def locate(rgb_u8, threshold=0.4, min_scale=0.5, max_scale=2.0, sign="auto", min_contrast=3.0):
    """Best template match over all scales.

    Returns dict(score, sign, scale, x, y, w, h, found). `score` is the NCC magnitude in [0,1]; sign tells
    whether the watermark is darker ('dark') or lighter ('light') than its surroundings.

    min_contrast gates out flat regions: NCC on a zero-variance patch is numerically meaningless (it can return
    spurious ~1.0 scores), so a match only counts if the local high-pass RMS of the patch reaches this many
    gray levels. Real watermarks measure ~8-20; flat patches measure ~0.
    """
    tpl = _template()
    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    hp = _highpass(gray, HP_SIGMA)
    hp2 = hp * hp
    energy_sum = None
    best = {"score": -1.0}
    # constant ~4.5% step between scales, so widening min/max_scale never coarsens the search
    if max_scale > min_scale:
        n_scales = int(np.ceil(np.log(max_scale / min_scale) / np.log(1.045))) + 1
        scales = np.geomspace(min_scale, max_scale, n_scales)
    else:
        scales = [min_scale]
    for s in scales:
        w, h = int(round(tpl.shape[1] * s)), int(round(tpl.shape[0] * s))
        if w < 12 or h < 6 or w > gray.shape[1] or h > gray.shape[0]:
            continue
        tpl_s = cv2.resize(tpl, (w, h), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        tpl_hp = _highpass(tpl_s, HP_SIGMA)
        if float(np.std(tpl_hp)) < 1e-6:
            continue
        resp = cv2.matchTemplate(hp, tpl_hp, cv2.TM_CCOEFF_NORMED)
        # local RMS of the high-pass under each window position (same layout as resp), via integral image
        if energy_sum is None:
            energy_sum = cv2.integral(hp2)            # (H+1, W+1) cumulative sums
        e = (energy_sum[h:h + resp.shape[0], w:w + resp.shape[1]] - energy_sum[0:resp.shape[0], w:w + resp.shape[1]]
             - energy_sum[h:h + resp.shape[0], 0:resp.shape[1]] + energy_sum[0:resp.shape[0], 0:resp.shape[1]])
        energy = np.sqrt(np.maximum(e / float(w * h), 0.0))
        resp = np.where(energy >= min_contrast, resp, 0.0)
        mn, mx, mn_loc, mx_loc = cv2.minMaxLoc(resp)
        if mn == 0.0 and mx == 0.0:
            continue
        # a watermark darker than its background anti-correlates with the (dark-glyph) template
        candidates = []
        if sign in ("auto", "dark") and mn < 0.0:
            candidates.append((-mn, "dark", mn_loc))
        if sign in ("auto", "light") and mx > 0.0:
            candidates.append((mx, "light", mx_loc))
        if not candidates:
            continue
        score, sgn, (x, y) = max(candidates, key=lambda c: c[0])
        if score > best["score"]:
            best = {"score": float(score), "sign": sgn, "scale": float(s), "x": int(x), "y": int(y), "w": w, "h": h}
    if best["score"] < 0.0:
        best = {"score": 0.0, "sign": "-", "scale": 1.0, "x": 0, "y": 0, "w": 0, "h": 0}
    best["found"] = best["score"] >= threshold
    return best


def corner_box(width, height):
    """Standard Doubao position (bottom-right), scaled with the image width. Fallback when nothing is detected."""
    s = min(4.0, max(0.2, width / REF_WIDTH))
    w, h = int(round(WM_W * s)), int(round(WM_H * s))
    x, y = width - int(round(MARGIN_RIGHT * s)) - w, height - int(round(MARGIN_BOTTOM * s)) - h
    return {"score": 0.0, "sign": "-", "scale": s, "x": max(0, x), "y": max(0, y),
            "w": min(w, width), "h": min(h, height), "found": False}


def rect_mask(height, width, box, pad):
    m = np.zeros((height, width), np.float32)
    x0, y0 = max(0, box["x"] - pad), max(0, box["y"] - pad)
    x1, y1 = min(width, box["x"] + box["w"] + pad), min(height, box["y"] + box["h"] + pad)
    if x1 > x0 and y1 > y0:
        m[y0:y1, x0:x1] = 1.0
    return m


def find_watermark(rgb_u8, threshold=0.4, fallback=True):
    """Locate the watermark in an RGB uint8 image. Falls back to the standard corner when nothing scores above
    the threshold (info['found'] tells which happened).

    Very large images are searched on a 2x (4x, ...) downscaled copy with the scale range divided accordingly:
    the relative 4.5% scale step is preserved and the search costs 4x less per step; the box is mapped back."""
    h, w = rgb_u8.shape[:2]
    lo, hi = auto_scale_range(w)
    k = 1
    while w // k > 2000:
        k *= 2
    if k == 1:
        r = locate(rgb_u8, threshold=threshold, min_scale=lo, max_scale=hi)
    else:
        small = cv2.resize(rgb_u8, (w // k, h // k), interpolation=cv2.INTER_AREA)
        r = locate(small, threshold=threshold, min_scale=lo / k, max_scale=hi / k)
        for key in ("x", "y", "w", "h"):
            r[key] = r[key] * k
        r["scale"] *= k
    if r["found"] or not fallback:
        return r
    c = corner_box(w, h)
    c["score"] = r["score"]
    return c
