"""Время работы пайплайна по этапам на текущем устройстве (запускайте на целевом устройстве).

  python scripts/benchmark.py samples/ --mode cascade --device cpu --warmup 3 --runs 30
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import argparse, statistics
from pathlib import Path

import cv2

from azs_prices import PriceReader

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder"); ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--mode", default="cascade"); ap.add_argument("--device", default=None)
    ap.add_argument("--warmup", type=int, default=3); ap.add_argument("--runs", type=int, default=30)
    a = ap.parse_args()
    imgs = [cv2.imread(str(p)) for p in sorted(Path(a.folder).rglob("*")) if p.suffix.lower() in EXT]
    imgs = [i for i in imgs if i is not None]
    assert imgs, "нет изображений"
    r = PriceReader.from_config(a.config, modes=(a.mode,), device=a.device)
    for i in range(a.warmup): r.read(imgs[i % len(imgs)], a.mode)
    acc = {}
    for i in range(a.runs):
        for k, v in r.read(imgs[i % len(imgs)], a.mode).timings_ms.items(): acc.setdefault(k, []).append(v)
    for k, v in acc.items():
        print(f"{k:8s} медиана {statistics.median(v):7.1f} мс   p95 {sorted(v)[int(0.95*(len(v)-1))]:7.1f} мс")
    try:
        import torch
        if torch.cuda.is_available():
            print(f"пик памяти GPU (torch): {torch.cuda.max_memory_allocated()/2**20:.0f} МБ")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
