"""Сквозная оценка «фото → список цен» для каскада и однопроходной модели.

Эталон: CSV с колонками image,prices (значения через «;»). Сравнение — как мультимножеств, числовое
(47.2 == 47.20). Метрики: доля фото с полностью верным списком цен, доля фото с верным числом цен,
Precision/Recall/F1 по ценам, время на кадр.

  python scripts/eval_e2e.py --images data/test_photos --gt data/gt_prices.csv --modes cascade single
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import argparse, json, statistics
from pathlib import Path

import cv2

from azs_prices import PriceReader
from azs_prices.metrics import load_gt, compare, aggregate


def fmt(x, nd=4):
    return f"{x:.{nd}f}".replace(".", ",")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True); ap.add_argument("--gt", required=True)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--modes", nargs="+", default=["cascade", "single"], choices=["cascade", "single"])
    ap.add_argument("--device", default=None); ap.add_argument("--out", default="results/e2e")
    a = ap.parse_args()

    gt = load_gt(a.gt)
    reader = PriceReader.from_config(a.config, modes=tuple(a.modes), device=a.device)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    summary, details = {}, {}
    for mode in a.modes:
        rows, times = [], []
        for name, gold in gt.items():
            img = cv2.imread(str(Path(a.images) / name))
            if img is None:
                print("нет изображения:", name); continue
            res = reader.read(img, mode)
            pred = res.price_values()
            tp, fp, fn = compare(pred, gold)
            rows.append(dict(image=name, pred=pred, gold=gold, tp=tp, fp=fp, fn=fn,
                             n_pred=len(pred), n_gold=len(gold)))
            times.append(res.timings_ms.get("total", 0.0))
        agg = aggregate(rows)
        agg["ms_per_image_median"] = statistics.median(times) if times else 0.0
        agg["ms_per_image_mean"] = statistics.mean(times) if times else 0.0
        summary[mode], details[mode] = agg, rows
        print(mode, json.dumps(agg, ensure_ascii=False))

    (out / "e2e_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8")
    (out / "e2e_details.json").write_text(json.dumps(details, ensure_ascii=False, indent=2), encoding="utf8")
    names = {"cascade": "Каскад", "single": "Одноэтапная модель"}
    lines = ["| Показатель | " + " | ".join(names[m] for m in a.modes) + " |", "|---|" + "---|" * len(a.modes)]
    rowsdef = [("Фото в оценке", "n_images", 0), ("Верный список цен на фото", "image_exact", 4),
               ("Верное число цен на фото", "count_correct", 4), ("Precision по ценам", "price_precision", 4),
               ("Recall по ценам", "price_recall", 4), ("F1 по ценам", "price_f1", 4),
               ("Время на кадр, мс (медиана)", "ms_per_image_median", 1)]
    for title, key, nd in rowsdef:
        lines.append(f"| {title} | " + " | ".join(fmt(summary[m][key], nd) if nd else str(summary[m][key])
                                                  for m in a.modes) + " |")
    (out / "e2e_table.md").write_text("\n".join(lines), encoding="utf8")
    print("\n".join(lines)); print("сохранено в", out)


if __name__ == "__main__":
    main()
