"""Экспорт моделей для целевого устройства (ONNX). Время и память нужно перемерить на устройстве.

  python scripts/export_onnx.py --detectors            # YOLO: stage1, stage2, single -> *.onnx
  python scripts/export_onnx.py --parseq               # PARSeq (эксперимент, см. README)
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import argparse
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--detectors", action="store_true"); ap.add_argument("--parseq", action="store_true")
    ap.add_argument("--half", action="store_true"); ap.add_argument("--out", default=str(ROOT / "weights" / "onnx"))
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf8")); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    if a.detectors:
        from ultralytics import YOLO
        for key in ("stage1", "stage2", "single"):
            m = YOLO(str(ROOT / cfg["weights"][key]))
            p = m.export(format="onnx", imgsz=cfg[key]["imgsz"], half=a.half, simplify=True)
            print(key, "→", p)

    if a.parseq:
        import torch
        from azs_prices.ocr import ParseqOCR
        ocr = ParseqOCR(str(ROOT / cfg["weights"]["ocr"]), device="cpu", fp16=False)
        net = ocr.net.eval()
        # Как в официальном tools/convert.py PARSeq: один проход (без авторегрессии и уточнения).
        # Это ДРУГОЙ режим декодирования, чем при оценке в отчёте: точность нужно перепроверить.
        net.decode_ar, net.refine_iters = False, 0
        H, W = ocr.size
        dummy = torch.randn(1, 3, H, W)
        path = out / "parseq_v2.onnx"
        torch.onnx.export(net, dummy, str(path), input_names=["image"], output_names=["logits"],
                          dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}}, opset_version=14)
        print("parseq →", path)


if __name__ == "__main__":
    main()
