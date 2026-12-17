"""Геометрия каскада (без зависимостей от torch/ultralytics, поэтому легко тестируется).

Все рамки — кортежи (x1, y1, x2, y2) в пикселях исходного кадра, если не оговорено иное.
"""
from __future__ import annotations

from typing import Sequence, Tuple

import cv2
import numpy as np

Box = Tuple[float, float, float, float]


def clip_box(box: Sequence[float], w: int, h: int) -> Box:
    x1, y1, x2, y2 = box
    return (max(0.0, min(float(x1), w)), max(0.0, min(float(y1), h)),
            max(0.0, min(float(x2), w)), max(0.0, min(float(y2), h)))


def box_center(box: Sequence[float]) -> Tuple[float, float]:
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def center_inside(inner: Sequence[float], outer: Sequence[float]) -> bool:
    cx, cy = box_center(inner)
    return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def crop_with_margin(img: np.ndarray, box: Sequence[float], margin: float):
    """Вырезка табло с полем `margin` (доля ширины/высоты рамки с каждой стороны).

    Возвращает (crop, ox, oy): смещение левого верхнего угла вырезки в исходном кадре.
    В обучении второй ступени использовалось поле 10 % (раздел 2.3 отчёта).
    """
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    mx, my = (x2 - x1) * margin, (y2 - y1) * margin
    X1, Y1 = max(0, int(np.floor(x1 - mx))), max(0, int(np.floor(y1 - my)))
    X2, Y2 = min(w, int(np.ceil(x2 + mx))), min(h, int(np.ceil(y2 + my)))
    if (X2 - X1) < 8 or (Y2 - Y1) < 8:      # как crop_region в ноутбуке обучения
        return None, 0, 0
    return img[Y1:Y2, X1:X2], X1, Y1


def resize_long_side(img: np.ndarray, target: int):
    """Приведение длинной стороны к `target` пикселям. Возвращает (image, scale)."""
    h, w = img.shape[:2]
    scale = target / float(max(h, w))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return cv2.resize(img, (nw, nh), interpolation=interp), scale


def remap_box(box: Sequence[float], ox: float, oy: float, scale: float) -> Box:
    """Рамка в координатах вырезки (после масштабирования) → координаты исходного кадра."""
    x1, y1, x2, y2 = box
    return (ox + x1 / scale, oy + y1 / scale, ox + x2 / scale, oy + y2 / scale)


def crop_price(img: np.ndarray, box: Sequence[float], pad: float = 0.04,
               min_h: int = 14, min_w: int = 24):
    """Вырезка цены для OCR. Повторяет обучающую выборку OCR: поле 4 % от ширины/высоты,
    окна меньше min_w × min_h пикселей пропускаются (ноутбук обучения OCR: REAL_PAD, MIN_BOX_*).
    """
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    if (x2 - x1) < min_w or (y2 - y1) < min_h:
        return None
    px, py = (x2 - x1) * pad, (y2 - y1) * pad
    X1, Y1 = max(0, int(x1 - px)), max(0, int(y1 - py))
    X2, Y2 = min(w, int(x2 + px)), min(h, int(y2 + py))
    if X2 <= X1 or Y2 <= Y1:
        return None
    return img[Y1:Y2, X1:X2]


def dedupe(items, iou_thr: float = 0.7, conf=lambda d: d.conf):
    """Подавление дублей (одна цена, найденная из двух перекрывающихся табло).
    items — объекты с атрибутом .box; conf(item) — уверенность; остаётся рамка с большей уверенностью."""
    keep = []
    for it in sorted(items, key=lambda d: -conf(d)):
        if all(iou(it.box, k.box) < iou_thr for k in keep):
            keep.append(it)
    return keep
