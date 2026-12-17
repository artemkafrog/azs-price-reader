"""Обёртка над детекторами Ultralytics YOLO (ступень 1, ступень 2, однопроходная модель)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

# Имена классов в источниках различаются (см. ноутбук: stele/stela, price_window/price_board)
ALIASES = {
    "stela": "stela", "stele": "stela",
    "price_board": "price_board", "price_window": "price_board",
    "one_price": "one_price",
}


@dataclass
class Detection:
    label: str
    conf: float
    box: Tuple[float, float, float, float]


def resolve_device(device: str = "auto") -> str:
    if device and device != "auto":
        return device
    try:
        import torch
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


class YoloDetector:
    def __init__(self, weights: str, imgsz: int, conf: float, iou: float = 0.7,
                 device: str = "auto", force_label: Optional[str] = None):
        from ultralytics import YOLO  # ленивый импорт: тесты геометрии не требуют ultralytics
        self.model = YOLO(weights)
        self.imgsz, self.conf, self.iou = int(imgsz), float(conf), float(iou)
        self.device = resolve_device(device)
        self.force_label = force_label

    def __call__(self, image_bgr: np.ndarray) -> List[Detection]:
        res = self.model.predict(image_bgr, imgsz=self.imgsz, conf=self.conf, iou=self.iou,
                                 device=self.device, verbose=False)[0]
        names = res.names
        out: List[Detection] = []
        if res.boxes is None or len(res.boxes) == 0:
            return out
        xyxy = res.boxes.xyxy.cpu().numpy()
        cls = res.boxes.cls.cpu().numpy().astype(int)
        conf = res.boxes.conf.cpu().numpy()
        for b, c, s in zip(xyxy, cls, conf):
            raw = str(names[int(c)]).strip().lower()
            label = self.force_label or ALIASES.get(raw, raw)
            out.append(Detection(label, float(s), tuple(float(v) for v in b)))
        return out
