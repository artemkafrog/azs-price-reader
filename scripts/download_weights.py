"""Скачивание весов.

Основной источник — ссылки из weights/manifest.json (GitHub Releases / Hugging Face Hub).
Запасной — папки Google Drive автора (--source drive): сотни мелких файлов Drive отдаёт с ограничениями.

  python scripts/download_weights.py                 # по manifest.json
  python scripts/download_weights.py --source drive  # запасной вариант (нужен gdown)
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import argparse, hashlib, json, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DETECTORS_DRIVE = "https://drive.google.com/drive/folders/1-1I3ymQNpza5N2lG3VFTSgKMKSyUzRGm"
OCR_DRIVE = "https://drive.google.com/drive/folders/1rqeRp_I4xNv7PtQcbYhPhm6w_VeWUxIr"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def from_manifest():
    files = json.load(open(ROOT / "weights" / "manifest.json", encoding="utf8"))["files"]
    missing_url = []
    for name, meta in files.items():
        dst = ROOT / meta["path"]
        if dst.exists() and (not meta.get("sha256") or sha256(dst) == meta["sha256"]):
            print("уже есть:", dst); continue
        if not meta.get("url", "").startswith("http"):
            missing_url.append(name); continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        print("скачиваю", name, "…")
        urllib.request.urlretrieve(meta["url"], dst)
        if meta.get("sha256") and sha256(dst) != meta["sha256"]:
            dst.unlink(); raise SystemExit(f"{name}: контрольная сумма не совпала")
        print("  →", dst)
    if missing_url:
        print("\nВ weights/manifest.json не заполнен url для:", ", ".join(missing_url))
        print("Заполните ссылки (weights/README.md) или используйте --source drive.")


def from_drive():
    import gdown
    d = ROOT / "weights" / "detectors"; d.mkdir(parents=True, exist_ok=True)
    gdown.download_folder(DETECTORS_DRIVE, output=str(d), quiet=False, use_cookies=False)
    print("Детекторы →", d, "(файлы могут лежать в подпапке, пайплайн найдёт их сам)")
    o = ROOT / "weights" / "ocr" / "parseq_v2"; o.mkdir(parents=True, exist_ok=True)
    try:
        gdown.download_folder(OCR_DRIVE, output=str(o), quiet=False, use_cookies=False)
    except Exception as e:
        print("\nOCR через gdown не скачался:", repr(e)[:200])
        print("Скачайте папку best в браузере, распакуйте в weights/ocr/parseq_v2/best и выполните:")
        print("python scripts/pack_ocr_checkpoint.py weights/ocr/parseq_v2/best --out weights/ocr/parseq_v2/best.pt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["manifest", "drive"], default="manifest")
    a = ap.parse_args()
    from_manifest() if a.source == "manifest" else from_drive()
