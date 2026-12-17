"""OCR значения цены: дообученный PARSeq (вариант parseq_v2 из раздела 3.4 отчёта)."""
from __future__ import annotations

import os
import struct
import tempfile
import zipfile
from pathlib import Path
from typing import List, Sequence, Tuple

import cv2
import numpy as np


def _find_checkpoint_file(path: Path) -> Path:
    """Drive/Kaggle иногда отдают чекпоинт как папку. Ищем внутри файл весов или распакованный zip."""
    if path.is_file():
        return path
    if not path.exists():
        # допускаем путь без расширения: weights/ocr/parseq_v2/best -> best.pt
        for ext in (".pt", ".pth"):
            if path.with_suffix(ext).is_file():
                return path.with_suffix(ext)
        raise FileNotFoundError(path)
    for pat in ("*.pt", "*.pth", "**/*.pt", "**/*.pth"):
        hits = sorted(p for p in path.glob(pat) if p.is_file())
        if hits:
            return hits[0]
    return path  # распакованный torch-архив (data.pkl внутри) обработает load_torch_checkpoint


def zip_unpacked_torch_archive(root: Path, dst: Path) -> Path:
    """Собирает .pt (zip) из распакованного torch-архива: data.pkl, data/, .data/, version, byteorder...
    Записи не сжимаются и выравниваются по 64 байта, как делает сам torch.save."""
    prefix = root.name
    files = sorted((f for f in root.rglob("*") if f.is_file()),
                   key=lambda f: (f.name != "data.pkl", f.relative_to(root).as_posix()))
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED) as z:
        for f in files:
            name = f"{prefix}/{f.relative_to(root).as_posix()}"
            zi = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_STORED
            pad = (-(z.fp.tell() + 30 + len(name.encode()))) % 64
            if 0 < pad < 4:
                pad += 64
            if pad:
                zi.extra = b"\xff\xff" + struct.pack("<H", pad - 4) + b"\0" * (pad - 4)
            z.writestr(zi, f.read_bytes())
    return dst


def load_torch_checkpoint(path: str):
    """torch.load для файла, папки с файлом или распакованного torch-архива (data.pkl)."""
    import torch
    p = _find_checkpoint_file(Path(path))
    if p.is_dir():
        root = p if (p / "data.pkl").exists() else next(
            (d for d in sorted(p.iterdir()) if d.is_dir() and (d / "data.pkl").exists()), None)
        if root is None:
            raise FileNotFoundError(f"В {p} нет ни .pt-файла, ни распакованного torch-архива (data.pkl)")
        p = zip_unpacked_torch_archive(root, Path(tempfile.mkdtemp()) / (root.name + ".pt"))
    try:
        return torch.load(str(p), map_location="cpu", weights_only=True)
    except Exception:
        return torch.load(str(p), map_location="cpu", weights_only=False)


class ParseqOCR:
    """Препроцессинг и декодирование совпадают с PQRec/pq_prep из ноутбука обучения."""

    def __init__(self, weights: str, device: str = "auto", repo: str = "baudm/parseq",
                 batch_size: int = 32, fp16: bool = True):
        import torch
        from .detector import resolve_device
        self.torch = torch
        self.device = resolve_device(device)
        self.batch_size = int(batch_size)
        self.fp16 = bool(fp16) and self.device.startswith("cuda")
        source = "local" if os.path.isdir(repo) else "github"
        # pretrained=False: веса всё равно заменяются дообученными; это не скачивает предобучение.
        try:
            net = torch.hub.load(repo, "parseq", pretrained=False, trust_repo=True, source=source)
        except AttributeError as e:
            if "jit" in str(e):
                raise RuntimeError(
                    f"timm 0.9.16 несовместим с torch {torch.__version__} (нет torch.jit.script). "
                    "Поставьте torch той же версии, что при обучении OCR: "
                    "pip install torch==2.11.0 torchvision --index-url https://download.pytorch.org/whl/cpu") from e
            raise
        ckpt = load_torch_checkpoint(weights)
        state = ckpt["net"] if isinstance(ckpt, dict) and "net" in ckpt else ckpt
        try:
            net.load_state_dict(state, strict=True)
        except RuntimeError as e:
            raise RuntimeError(
                "Чекпоинт OCR не подходит к архитектуре PARSeq (baudm/parseq). Проверьте, что указан best от "
                "parseq_v2, а не другая модель (EasyOCR/MRNet) и не оптимизатор. " + str(e)[:400]) from e
        self.net = net.to(self.device).eval()
        self.size = tuple(self.net.hparams.img_size)  # (H, W) = (32, 128)

    def _prep(self, im: np.ndarray):
        H, W = self.size
        im = cv2.cvtColor(cv2.resize(im, (W, H), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)
        t = self.torch.from_numpy(im).permute(2, 0, 1).float().div(255).sub(0.5).div(0.5)
        return t

    def read(self, crops: Sequence[np.ndarray]) -> List[Tuple[str, float]]:
        out: List[Tuple[str, float]] = []
        torch = self.torch
        with torch.no_grad():
            for i in range(0, len(crops), self.batch_size):
                x = torch.stack([self._prep(c) for c in crops[i:i + self.batch_size]]).to(self.device)
                with torch.autocast("cuda", dtype=torch.float16, enabled=self.fp16):
                    logits = self.net(x)
                labels, confs = self.net.tokenizer.decode(logits.float().softmax(-1))
                out += [(l, float(c.mean()) if len(c) else 0.0) for l, c in zip(labels, confs)]
        return out
