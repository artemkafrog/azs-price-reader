"""Заготовка эталонной разметки для сквозной оценки.

Прогоняет пайплайн по папке с тестовыми фото и пишет CSV (image,prices) с предсказанными ценами и
картинки с разметкой. Дальше вы ПРАВИТЕ CSV вручную (по картинкам): оставляете только те цены,
которые реально видны и читаемы на фото, значения через «;». Это и есть эталон для eval_e2e.py.

  python scripts/make_gt_template.py data/test_photos --out data/gt_prices.csv --review data/review
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import argparse, csv
from pathlib import Path

import cv2

from azs_prices import PriceReader
from azs_prices.viz import draw

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder"); ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--mode", default="cascade"); ap.add_argument("--out", default="data/gt_prices.csv")
    ap.add_argument("--review", default="data/review"); ap.add_argument("--device", default=None)
    a = ap.parse_args()
    reader = PriceReader.from_config(a.config, modes=(a.mode,), device=a.device)
    Path(a.review).mkdir(parents=True, exist_ok=True); Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in Path(a.folder).rglob("*") if p.suffix.lower() in EXT)
    with open(a.out, "w", encoding="utf8", newline="") as f:
        w = csv.writer(f); w.writerow(["image", "prices"])
        for p in files:
            img = cv2.imread(str(p))
            if img is None: continue
            res = reader.read(img, a.mode)
            w.writerow([p.name, ";".join(res.price_values())])
            cv2.imwrite(str(Path(a.review) / f"{p.stem}_pred.jpg"), draw(img, res))
    print(f"{len(files)} фото → {a.out}; картинки для проверки: {a.review}")


if __name__ == "__main__":
    main()
