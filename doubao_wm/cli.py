"""Command line: python -m doubao_wm <image or folder> [more ...] [-o OUT_DIR] [--threshold 0.4] ..."""

import argparse
import os
import sys

from . import lama, pipeline


def build_parser():
    p = argparse.ArgumentParser(
        prog="doubao_wm", description="去除豆包图片右下角的「豆包 AI生成」水印（自动检测位置，LaMa 修复）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("inputs", nargs="+", help="图片文件或文件夹（文件夹只处理其中的图片，不含子文件夹）")
    p.add_argument("-o", "--output", help="输出文件夹（默认：原图旁边的「去水印」子文件夹，文件名不变）")
    p.add_argument("--threshold", type=float, default=0.4, help="检测阈值，默认 0.40；漏检就调低（最低 0.30）")
    p.add_argument("--no-fallback", action="store_true", help="没检测到水印时跳过该图，而不是按右下角处理")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto", help="LaMa 运行设备，默认自动")
    p.add_argument("--recursive", action="store_true", help="包含子文件夹")
    p.add_argument("--skip-existing", action="store_true", help="输出文件已存在时跳过")
    return p


def main(argv=None, log=print):
    a = build_parser().parse_args(argv)
    files = pipeline.collect_inputs(a.inputs, a.recursive, log)
    if not files:
        log("没有找到图片（支持 jpg / png / webp / bmp / tif）")
        return 1
    log(f"共 {len(files)} 张图片；LaMa 模型加载中 ...")
    dev = lama.warmup(a.device, log)
    log(f"设备：{'CUDA 显卡' if dev == 'cuda' else 'CPU'}")
    done = skipped = warned = failed = 0
    for i, src in enumerate(files, 1):
        dst = (os.path.join(a.output, os.path.basename(src)) if a.output
               else pipeline.default_output(src))
        name = os.path.basename(src)
        if a.skip_existing and os.path.exists(dst):
            skipped += 1
            log(f"[{i}/{len(files)}] 已存在，跳过  {name}")
            continue
        try:
            info = pipeline.process_file(src, dst, a.threshold, not a.no_fallback, a.device, log)
        except Exception as e:  # noqa: BLE001 - report and go on with the next image
            failed += 1
            log(f"[{i}/{len(files)}] 出错  {name}: {e}")
            continue
        if info["box"]["found"]:
            done += 1
        else:
            warned += 1
        log(f"[{i}/{len(files)}] {pipeline.describe(info)}  ->  {info['dst']}")
    summary = f"完成：去除 {done} 张" + (f"，未检测到 {warned} 张（已按右下角处理）" if warned else "") \
        + (f"，跳过 {skipped} 张" if skipped else "") + (f"，出错 {failed} 张" if failed else "")
    log(summary)
    return 1 if failed else 0


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass
    sys.exit(main())
