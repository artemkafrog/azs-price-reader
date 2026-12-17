"""Сквозные метрики «фото → список цен» (без зависимостей от моделей)."""
from __future__ import annotations

import csv
from collections import Counter
from typing import Dict, Iterable, List

from .postprocess import norm_price


def parse_prices(cell: str) -> List[str]:
    """«47.20; 47.70» → ['47.2', '47.7'] (числовая нормализация)."""
    vals = [norm_price(v) for v in str(cell or "").replace(",", ".").split(";")]
    return [v for v in vals if v]


def load_gt(path: str) -> Dict[str, List[str]]:
    """CSV с колонками image,prices; prices — значения через «;». Пустое значение = на фото нет читаемых цен."""
    gt = {}
    with open(path, encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            gt[row["image"].strip()] = parse_prices(row.get("prices", ""))
    return gt


def compare(pred: Iterable[str], gold: Iterable[str]):
    """Сравнение как мультимножеств: возвращает (TP, FP, FN)."""
    p, g = Counter(norm_price(x) for x in pred if norm_price(x)), Counter(gold)
    tp = sum((p & g).values())
    return tp, sum(p.values()) - tp, sum(g.values()) - tp


def aggregate(per_image: List[dict]) -> dict:
    n = len(per_image)
    tp = sum(r["tp"] for r in per_image); fp = sum(r["fp"] for r in per_image); fn = sum(r["fn"] for r in per_image)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {
        "n_images": n,
        "image_exact": sum(r["fp"] == 0 and r["fn"] == 0 for r in per_image) / n if n else 0.0,
        "count_correct": sum(r["n_pred"] == r["n_gold"] for r in per_image) / n if n else 0.0,
        "price_precision": prec, "price_recall": rec, "price_f1": f1,
        "tp": tp, "fp": fp, "fn": fn,
    }
