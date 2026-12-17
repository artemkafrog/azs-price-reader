"""Фото (или папка) → JSON с рамками и значениями цен.

  python scripts/predict.py samples/ --mode cascade --out out/ --draw
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import argparse, json, time
from pathlib import Path

import cv2

from azs_prices import PriceReader
from azs_prices.viz import draw

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", help="изображение или папка")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--mode", choices=["cascade", "single"], default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="out")
    ap.add_argument("--draw", action="store_true", help="сохранить изображения с разметкой")
    a = ap.parse_args()

    import yaml
    mode = a.mode or yaml.safe_load(open(a.config, encoding="utf8")).get("mode", "cascade")
    reader = PriceReader.from_config(a.config, modes=(mode,), device=a.device)
    src = Path(a.source)
    files = sorted(p for p in src.rglob("*") if p.suffix.lower() in EXT) if src.is_dir() else [src]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    all_res = {}
    for f in files:
        img = cv2.imread(str(f))
        if img is None:
            print("не удалось прочитать", f); continue
        res = reader.read(img, mode)
        d = res.to_dict(); all_res[f.name] = d
        print(f"{f.name}: {d['prices']}  ({d['timings_ms'].get('total', 0):.0f} мс)")
        if a.draw:
            cv2.imwrite(str(out / f"{f.stem}_pred.jpg"), draw(img, res))
    (out / "predictions.json").write_text(json.dumps(all_res, ensure_ascii=False, indent=2), encoding="utf8")
    print("сохранено:", out / "predictions.json")


if __name__ == "__main__":
    main()
