"""Сквозная логика пайплайна на заглушках детекторов и OCR (без весов)."""
import numpy as np
from azs_prices.detector import Detection
from azs_prices.pipeline import PriceReader

CFG = {
    "mode": "cascade",
    "stage1": {"imgsz": 640}, "stage2": {"imgsz": 640, "board_margin": 0.10},
    "single": {"imgsz": 1280, "keep_orphan_prices": False},
    "ocr": {"pad": 0.04, "min_box_h": 14, "min_box_w": 24, "min_conf": 0.0},
    "postprocess": {"fuel_grade_prefixes": ["92", "95", "98"]},
}


class FakeOCR:
    def read(self, crops):
        return [("9547.20", 0.9) for _ in crops]


def test_cascade_remaps_boxes_to_frame():
    img = np.zeros((1000, 2000, 3), np.uint8)
    stage1 = lambda im: [Detection("stela", .9, (300, 200, 900, 900)),
                         Detection("price_board", .9, (400, 300, 800, 500))]
    # вырезка: смещение (360,280), 240x480 -> масштаб 640/480
    stage2 = lambda im: [Detection("one_price", .8, (100, 60, 300, 140))]
    r = PriceReader(CFG, stage1, stage2, None, FakeOCR()).read(img, "cascade")
    p = r.boards[0].prices[0]
    assert np.allclose(p.box, (435, 325, 585, 385))
    assert p.text == "47.20" and p.valid and r.boards[0].stela_id == 0
    assert r.price_values() == ["47.20"]
    assert r.to_dict()["prices"] == ["47.20"]


def test_single_assigns_by_center_and_drops_orphans():
    img = np.zeros((1000, 2000, 3), np.uint8)
    single = lambda im: [Detection("price_board", .9, (100, 100, 700, 400)),
                         Detection("one_price", .8, (150, 150, 300, 220)),      # внутри табло
                         Detection("one_price", .8, (1200, 600, 1400, 700))]    # сирота
    r = PriceReader(CFG, None, None, single, FakeOCR()).read(img, "single")
    assert len(r.boards) == 1 and len(r.boards[0].prices) == 1 and r.orphan_prices == []
    CFG2 = {**CFG, "single": {"imgsz": 1280, "keep_orphan_prices": True}}
    r = PriceReader(CFG2, None, None, single, FakeOCR()).read(img, "single")
    assert len(r.orphan_prices) == 1


def test_duplicate_price_from_overlapping_boards_removed():
    img = np.zeros((1000, 2000, 3), np.uint8)
    stage1 = lambda im: [Detection("price_board", .9, (400, 300, 800, 500)),
                         Detection("price_board", .8, (410, 305, 805, 505))]
    stage2 = lambda im: [Detection("one_price", .8, (100, 60, 300, 140))]
    r = PriceReader(CFG, stage1, stage2, None, FakeOCR()).read(img, "cascade")
    assert len(r.all_prices) == 1


def test_single_price_goes_to_smallest_containing_board():
    img = np.zeros((1000, 2000, 3), np.uint8)
    single = lambda im: [Detection("price_board", .9, (0, 0, 1000, 800)),
                         Detection("price_board", .9, (100, 100, 500, 400)),
                         Detection("one_price", .8, (150, 150, 300, 220))]
    r = PriceReader(CFG, None, None, single, FakeOCR()).read(img, "single")
    sizes = {b.id: len(b.prices) for b in r.boards}
    small = min(r.boards, key=lambda b: (b.box[2] - b.box[0]) * (b.box[3] - b.box[1]))
    assert len(small.prices) == 1 and sum(sizes.values()) == 1


def test_resolve_weight_searches_subfolders(tmp_path):
    import pytest
    from azs_prices.pipeline import resolve_weight
    (tmp_path / "weights" / "detectors" / "final_runs" / "stage1").mkdir(parents=True)
    f = tmp_path / "weights" / "detectors" / "final_runs" / "stage1" / "stage1_best.pt"
    f.write_bytes(b"x")
    assert resolve_weight(str(tmp_path / "weights" / "detectors" / "stage1_best.pt")) == str(f)
    with pytest.raises(FileNotFoundError):
        resolve_weight(str(tmp_path / "weights" / "detectors" / "nope.pt"))
