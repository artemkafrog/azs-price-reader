"""Сквозной пайплайн: фото → стела/табло → цены → значения.

Два режима (раздел 2.2 отчёта):
  * cascade — ступень 1 (стела, табло, вход 640) → вырезка табло с полем 10 % (длинная сторона 640)
              → ступень 2 (one_price) → пересчёт рамок в координаты кадра → OCR;
  * single  — одна модель на целом кадре (вход 1280) ищет все три класса, цены привязываются к табло
              по центру рамки; далее тот же OCR.
Детекторы и OCR передаются как зависимости, поэтому логику можно тестировать без моделей.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import yaml

from . import geometry as G
from .postprocess import clean_price


@dataclass
class Stela:
    id: int
    box: tuple
    conf: float


@dataclass
class Price:
    box: tuple                 # в координатах исходного кадра
    det_conf: float
    board_id: int              # -1: табло не найдено (только режим single, keep_orphans)
    text: str = ""
    ocr_conf: float = 0.0
    valid: bool = False
    raw_text: str = ""


@dataclass
class Board:
    id: int
    box: tuple
    conf: float
    stela_id: int = -1
    prices: List[Price] = field(default_factory=list)


@dataclass
class Result:
    image_size: tuple          # (width, height)
    mode: str
    stelas: List[Stela] = field(default_factory=list)
    boards: List[Board] = field(default_factory=list)
    orphan_prices: List[Price] = field(default_factory=list)
    timings_ms: Dict[str, float] = field(default_factory=dict)

    @property
    def all_prices(self) -> List[Price]:
        ps = [p for b in self.boards for p in b.prices]
        return ps + list(self.orphan_prices)

    def price_values(self, valid_only: bool = True) -> List[str]:
        return [p.text for p in self.all_prices if p.text and (p.valid or not valid_only)]

    def to_dict(self) -> dict:
        r = lambda b: [round(float(v), 1) for v in b]
        return {
            "image_size": list(self.image_size), "mode": self.mode,
            "stelas": [{"id": s.id, "box": r(s.box), "conf": round(s.conf, 4)} for s in self.stelas],
            "boards": [{
                "id": b.id, "box": r(b.box), "conf": round(b.conf, 4), "stela_id": b.stela_id,
                "prices": [{"box": r(p.box), "det_conf": round(p.det_conf, 4), "text": p.text,
                            "ocr_conf": round(p.ocr_conf, 4), "valid": p.valid} for p in b.prices],
            } for b in self.boards],
            "orphan_prices": [{"box": r(p.box), "det_conf": round(p.det_conf, 4), "text": p.text,
                               "ocr_conf": round(p.ocr_conf, 4), "valid": p.valid}
                              for p in self.orphan_prices],
            "prices": self.price_values(valid_only=True),
            "timings_ms": {k: round(v, 2) for k, v in self.timings_ms.items()},
        }


def resolve_weight(path: str) -> str:
    """Путь к весам детектора. Если файла нет по указанному пути, ищем файл с таким именем
    в подпапках ближайшей существующей родительской папки (Drive отдаёт вложенные папки, напр. final_runs/...)."""
    p = Path(path)
    if p.exists():
        return str(p)
    base = p.parent
    while not base.exists() and base != base.parent:
        base = base.parent
    hits = sorted(h for h in base.rglob(p.name) if h.is_file())
    if not hits:
        raise FileNotFoundError(
            f"Не найден файл весов {p.name} (искали в {base}). Выполните: find weights -name '*.pt' "
            f"и положите файл в {p.parent} или поправьте config.yaml.")
    if len(hits) > 1:
        print(f"[weights] {p.name}: найдено {len(hits)} файлов, берём {hits[0]}")
    else:
        print(f"[weights] {p.name} → {hits[0]}")
    return str(hits[0])


def _sort_reading_order(items):
    return sorted(items, key=lambda it: (G.box_center(it.box)[1], G.box_center(it.box)[0]))


class PriceReader:
    def __init__(self, cfg: dict, stage1=None, stage2=None, single=None, ocr=None):
        self.cfg = cfg
        self.stage1, self.stage2, self.single, self.ocr = stage1, stage2, single, ocr

    # ---------- построение из config.yaml ----------
    @classmethod
    def from_config(cls, path: str = "config.yaml", modes: Sequence[str] = ("cascade",),
                    device: Optional[str] = None, root: Optional[str] = None):
        from .detector import YoloDetector
        from .ocr import ParseqOCR
        cfg = yaml.safe_load(open(path, encoding="utf8"))
        base = Path(root) if root else Path(path).resolve().parent
        w = {k: str(base / v) for k, v in cfg["weights"].items()}
        for k in ("stage1", "stage2", "single"):
            needed = {"stage1": "cascade", "stage2": "cascade", "single": "single"}[k]
            if needed in modes:
                w[k] = resolve_weight(w[k])
        dev = device or cfg.get("device", "auto")
        s1 = s2 = sg = None
        if "cascade" in modes:
            c = cfg["stage1"]; s1 = YoloDetector(w["stage1"], c["imgsz"], c["conf"], c.get("iou", 0.7), dev)
            c = cfg["stage2"]; s2 = YoloDetector(w["stage2"], c["imgsz"], c["conf"], c.get("iou", 0.7), dev,
                                                 force_label="one_price")
        if "single" in modes:
            c = cfg["single"]; sg = YoloDetector(w["single"], c["imgsz"], c["conf"], c.get("iou", 0.7), dev)
        o = cfg["ocr"]
        ocr = ParseqOCR(w["ocr"], dev, o.get("parseq_repo", "baudm/parseq"), o.get("batch_size", 32),
                        o.get("fp16", True))
        return cls(cfg, s1, s2, sg, ocr)

    # ---------- детекция ----------
    def _detect_cascade(self, img: np.ndarray, res: Result):
        c2 = self.cfg["stage2"]
        t = time.perf_counter()
        dets = self.stage1(img)
        res.timings_ms["stage1"] = (time.perf_counter() - t) * 1000
        stelas = [d for d in dets if d.label == "stela"]
        boards = [d for d in dets if d.label == "price_board"]
        res.stelas = [Stela(i, d.box, d.conf) for i, d in enumerate(_sort_reading_order_det(stelas))]
        boards = _sort_reading_order_det(boards)

        t = time.perf_counter()
        for bi, bd in enumerate(boards):
            board = Board(bi, bd.box, bd.conf)
            crop, ox, oy = G.crop_with_margin(img, bd.box, c2.get("board_margin", 0.10))
            if crop is not None:
                small, scale = G.resize_long_side(crop, c2["imgsz"])
                for pd in self.stage2(small):
                    box = G.clip_box(G.remap_box(pd.box, ox, oy, scale), img.shape[1], img.shape[0])
                    board.prices.append(Price(box, pd.conf, bi))
            res.boards.append(board)
        res.timings_ms["stage2"] = (time.perf_counter() - t) * 1000
        # одна и та же цена из двух перекрывающихся табло → оставляем одну
        self._dedupe_across_boards(res)

    def _detect_single(self, img: np.ndarray, res: Result):
        t = time.perf_counter()
        dets = self.single(img)
        res.timings_ms["single"] = (time.perf_counter() - t) * 1000
        res.stelas = [Stela(i, d.box, d.conf) for i, d in
                      enumerate(_sort_reading_order_det([d for d in dets if d.label == "stela"]))]
        boards = _sort_reading_order_det([d for d in dets if d.label == "price_board"])
        res.boards = [Board(i, d.box, d.conf) for i, d in enumerate(boards)]
        keep_orphans = self.cfg["single"].get("keep_orphan_prices", False)
        for d in dets:
            if d.label != "one_price":
                continue
            inside = [b for b in res.boards if G.center_inside(d.box, b.box)]
            # при нескольких табло — меньшее по площади (как assign_prices в ноутбуках)
            owner = min(inside, key=lambda b: (b.box[2] - b.box[0]) * (b.box[3] - b.box[1])) if inside else None
            if owner is not None:
                owner.prices.append(Price(d.box, d.conf, owner.id))
            elif keep_orphans:
                res.orphan_prices.append(Price(d.box, d.conf, -1))

    @staticmethod
    def _dedupe_across_boards(res: Result):
        allp = [p for b in res.boards for p in b.prices]
        keep = G.dedupe(allp, 0.7, conf=lambda p: p.det_conf)
        ids = {id(p) for p in keep}
        for b in res.boards:
            b.prices = [p for p in b.prices if id(p) in ids]

    # ---------- основной вызов ----------
    def read(self, img: np.ndarray, mode: Optional[str] = None) -> Result:
        mode = mode or self.cfg.get("mode", "cascade")
        h, w = img.shape[:2]
        res = Result(image_size=(w, h), mode=mode)
        t0 = time.perf_counter()
        if mode == "cascade":
            self._detect_cascade(img, res)
        elif mode == "single":
            self._detect_single(img, res)
        else:
            raise ValueError(f"неизвестный режим: {mode}")

        # привязка табло к стеле
        for b in res.boards:
            s = next((s for s in res.stelas if G.center_inside(b.box, s.box)), None)
            b.stela_id = s.id if s else -1
        for b in res.boards:
            b.prices = _sort_reading_order(b.prices)

        # OCR
        o = self.cfg["ocr"]
        prefixes = tuple(self.cfg.get("postprocess", {}).get("fuel_grade_prefixes", ("92", "95", "98")))
        todo, crops = [], []
        for p in res.all_prices:
            c = G.crop_price(img, p.box, o.get("pad", 0.04), o.get("min_box_h", 14), o.get("min_box_w", 24))
            if c is not None:
                todo.append(p); crops.append(c)
        t = time.perf_counter()
        reads = self.ocr.read(crops) if crops else []
        res.timings_ms["ocr"] = (time.perf_counter() - t) * 1000
        min_conf = float(o.get("min_conf", 0.0))
        for p, (raw, conf) in zip(todo, reads):
            p.raw_text, p.ocr_conf = raw, conf
            p.text, p.valid = clean_price(raw, prefixes)
            if conf < min_conf:
                p.valid = False
        res.timings_ms["total"] = (time.perf_counter() - t0) * 1000
        return res


def _sort_reading_order_det(dets):
    return sorted(dets, key=lambda d: (G.box_center(d.box)[1], G.box_center(d.box)[0]))
