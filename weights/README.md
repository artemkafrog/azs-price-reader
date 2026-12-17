# Веса

Файлы не хранятся в git. Скачайте `python scripts/download_weights.py` или вручную:

| Файл | Куда | Назначение |
|---|---|---|
| `stage1_best.pt` | `weights/detectors/` | стела, табло (вход 640) |
| `stage2_best.pt` | `weights/detectors/` | цены на вырезке табло (вход 640) |
| `single3_best.pt` | `weights/detectors/` | три класса на целом кадре (вход 1280) |
| `best` / `best.pt` (PARSeq v2) | `weights/ocr/parseq_v2/` | OCR; сохранён как `state_dict` модели `baudm/parseq` |

Для публикации: загрузите веса в GitHub Releases или на Hugging Face Hub и замените ссылки в `scripts/download_weights.py`.
Папка `best` на Drive — это распакованный torch-архив (`data.pkl`, `data/`, `.data/`, `version`, `byteorder`, ...).
`ocr.py` сам собирает из неё временный `.pt` (zip без сжатия, выравнивание 64 байта) и загружает `state_dict`
строго: если веса не от PARSeq, будет понятная ошибка. Остальные папки (`ckpt.pt`, `*_legacy_*`) для инференса не нужны.
Если загрузка всё же не удалась, откройте исходную среду обучения и пересохраните: `torch.save(net.state_dict(), "best.pt")`.
