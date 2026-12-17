"""Упаковка распакованного torch-архива (папка best с data.pkl, data/, .data/ ...) в ОДИН файл .pt.

Зачем: папка из сотен мелких файлов плохо качается с Google Drive (лимит обращений). Один файл ~90 МБ
качается без проблем; его можно выложить на Drive/GitHub Releases/Hugging Face.

  python scripts/pack_ocr_checkpoint.py weights/ocr/parseq_v2/best --out weights/ocr/parseq_v2/best.pt
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import argparse
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="папка best (или файл .pt)")
    ap.add_argument("--out", default="weights/ocr/parseq_v2/best.pt")
    a = ap.parse_args()
    import torch
    from azs_prices.ocr import load_torch_checkpoint
    ckpt = load_torch_checkpoint(a.src)
    state = ckpt["net"] if isinstance(ckpt, dict) and "net" in ckpt else ckpt
    n = sum(v.numel() for v in state.values() if hasattr(v, "numel"))
    print(f"тензоров: {len(state)}, параметров: {n/1e6:.3f} млн (ожидается ≈23,833 для PARSeq)")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, a.out)
    print("сохранено:", a.out, f"({Path(a.out).stat().st_size/2**20:.1f} МБ)")


if __name__ == "__main__":
    main()
