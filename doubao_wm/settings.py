"""Remembered settings: settings.json next to the executable (portable) or in the project folder."""

import json
import os

from .paths import user_root

DEFAULTS = {
    # detection
    "threshold": 0.4,            # 0.30 - 0.60 in the UI
    "fallback": True,            # nothing found -> standard bottom-right corner
    # output
    "output_mode": "beside",     # beside: `<image dir>/去水印/`  |  custom: output_dir
    "output_dir": "",
    "naming": "keep",            # keep: same file name  |  suffix: stem + suffix
    "suffix": "_去水印",
    "format": "keep",            # keep: source format  |  png  |  jpg
    "jpeg_quality": 95,
    "on_exist": "skip",          # skip | overwrite | number
    "recursive": False,          # include sub-folders when a folder is added
    # engine / view
    "device": "auto",            # auto | cpu | cuda
    "show_box": True,
    "window": None,              # [x, y, w, h]
}


def path():
    return os.environ.get("DOUBAO_WM_SETTINGS") or os.path.join(user_root(), "settings.json")


def load():
    cfg = dict(DEFAULTS)
    try:
        with open(path(), encoding="utf-8") as f:
            data = json.load(f)
        for k in DEFAULTS:
            if k in data and isinstance(data[k], type(DEFAULTS[k]) if DEFAULTS[k] is not None else object):
                cfg[k] = data[k]
    except (OSError, ValueError):
        pass
    cfg["threshold"] = min(0.9, max(0.2, float(cfg["threshold"])))
    cfg["jpeg_quality"] = int(min(100, max(60, int(cfg["jpeg_quality"]))))
    if cfg["output_mode"] not in ("beside", "custom") or not cfg["output_dir"]:
        cfg["output_mode"] = "beside"
    for key, allowed in (("naming", ("keep", "suffix")), ("format", ("keep", "png", "jpg")),
                         ("on_exist", ("skip", "overwrite", "number")), ("device", ("auto", "cpu", "cuda"))):
        if cfg[key] not in allowed:
            cfg[key] = DEFAULTS[key]
    return cfg


def save(cfg):
    try:
        os.makedirs(os.path.dirname(path()), exist_ok=True)
        with open(path(), "w", encoding="utf-8") as f:
            json.dump({k: cfg.get(k) for k in DEFAULTS}, f, ensure_ascii=False, indent=2)
    except OSError:
        pass
