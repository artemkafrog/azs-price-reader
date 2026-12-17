"""Скачивание весов с Google Drive (папки должны быть открыты по ссылке).

  pip install gdown
  python scripts/download_weights.py            # детекторы + OCR
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import argparse, shutil
from pathlib import Path

DETECTORS = "https://drive.google.com/drive/folders/1-1I3ymQNpza5N2lG3VFTSgKMKSyUzRGm"
OCR = "https://drive.google.com/drive/folders/1rqeRp_I4xNv7PtQcbYhPhm6w_VeWUxIr"
ROOT = Path(__file__).resolve().parents[1]


def main():
    import gdown
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["detectors", "ocr"])
    a = ap.parse_args()
    if a.only in (None, "detectors"):
        d = ROOT / "weights" / "detectors"; d.mkdir(parents=True, exist_ok=True)
        gdown.download_folder(DETECTORS, output=str(d), quiet=False, use_cookies=False)
        print("Детекторы →", d, "(нужны stage1_best.pt, stage2_best.pt, single3_best.pt)")
    if a.only in (None, "ocr"):
        d = ROOT / "weights" / "ocr" / "parseq_v2"; d.mkdir(parents=True, exist_ok=True)
        gdown.download_folder(OCR, output=str(d), quiet=False, use_cookies=False)
        print("OCR →", d, "(ожидается best / best.pt; если в папке лишнее — оставьте только best)")


if __name__ == "__main__":
    main()
