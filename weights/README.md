# Веса

Файлы весов **не хранятся в git** (`*.pt` в `.gitignore`). Они лежат во внешнем хранилище, ссылки — в `manifest.json`.

| Файл | Путь в проекте | Назначение |
|---|---|---|
| `stage1_best.pt` | `weights/detectors/` | стела, табло (вход 640) |
| `stage2_best.pt` | `weights/detectors/` | цены на вырезке табло (вход 640) |
| `single3_best.pt` | `weights/detectors/` | три класса на целом кадре (вход 1280) |
| `parseq_v2_best.pt` | `weights/ocr/parseq_v2/best.pt` | OCR: `state_dict` PARSeq (baudm/parseq), ~91 МБ |

## Как опубликовать (один раз)

**Вариант A — GitHub Releases** (проще всего, лимит 2 ГБ на файл):

```bash
cp weights/ocr/parseq_v2/best.pt /tmp/parseq_v2_best.pt        # у файла должно быть уникальное имя
gh release create v0.1.0 weights/detectors/stage1_best.pt weights/detectors/stage2_best.pt \
   weights/detectors/single3_best.pt /tmp/parseq_v2_best.pt \
   --title "Weights v0.1.0" --notes "Детекторы YOLO26m и OCR PARSeq v2"
```

URL файлов: `https://github.com/<user>/<repo>/releases/download/v0.1.0/<имя файла>`.

**Вариант B — Hugging Face Hub** (удобно для моделей; нужен аккаунт):

```bash
pip install -U huggingface_hub
hf auth login
hf repo create azs-price-reader --repo-type model
hf upload <user>/azs-price-reader weights/detectors/stage1_best.pt stage1_best.pt
# аналогично для остальных файлов; URL: https://huggingface.co/<user>/azs-price-reader/resolve/main/<файл>
```

Затем впишите URL в `manifest.json` (и, по желанию, `sha256sum <файл>`) и закоммитьте манифест.
Проверка с чистого клона: `python scripts/download_weights.py`.

## Запасной вариант

`python scripts/download_weights.py --source drive` — из папок Google Drive автора. Папка OCR `best` — сотни мелких файлов;
Drive может отказывать (лимит обращений). Тогда скачайте её в браузере, распакуйте и упакуйте в один файл:
`python scripts/pack_ocr_checkpoint.py weights/ocr/parseq_v2/best --out weights/ocr/parseq_v2/best.pt`.
Файлы детекторов можно оставить в подпапке (например `weights/detectors/final/`): пайплайн ищет их рекурсивно.
