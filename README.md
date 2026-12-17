# azs-price-reader — распознавание цен на информационных стелах АЗС

Сквозной пайплайн **фото → стела → табло → цена → значение**, разработанный в рамках учебной практики
(СПбГУ, «Искусственный интеллект и наука о данных»). Входное изображение — фотография стелы АЗС;
выход — JSON с рамками стелы, табло и отдельных цен в координатах исходного кадра и распознанными значениями.

```
фото ─► ступень 1: YOLO26m (640)     ─► стела, price_board
        вырезка табло (поле 10 %, длинная сторона 640)
     ─► ступень 2: YOLO26m (one_price) ─► рамки цен → пересчёт в координаты кадра
     ─► OCR: PARSeq v2 (поле 4 %)      ─► «47.20»
```

Для сравнения доступна однопроходная схема (`--mode single`): одна модель (вход 1280) ищет все три класса,
цены привязываются к табло по центру рамки, дальше тот же OCR. Подробно — в [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Установка и быстрый старт

Запускайте из **терминала в виртуальном окружении**, а не командой `!pip` в ноутбуке: торч с CUDA — несколько ГБ,
установка внутри живого ядра может подвесить редактор. Нужно ≈6 ГБ свободного места на диске (с CUDA).

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
# без видеокарты (быстро и легко, ~200 МБ):
pip install "torch==2.11.0" torchvision --index-url https://download.pytorch.org/whl/cpu   # версия как при обучении OCR
# с видеокартой NVIDIA этот шаг можно пропустить — torch подтянется сам
pip install -r requirements.txt
python scripts/download_weights.py                        # веса по ссылкам из weights/manifest.json → weights/
python scripts/predict.py samples/ --draw                 # результаты в out/
```

Необязательное (`requirements-extra.txt`): демо Gradio, ONNX, pytest. В Colab/Kaggle torch уже установлен:
`pip install ultralytics==8.4.227 pytorch-lightning==2.0.9 timm==0.9.16 nltk gdown`.

Пример результата (`out/predictions.json`):

```json
{"photo.jpg": {"mode": "cascade", "prices": ["47.20", "47.70"],
  "boards": [{"id": 0, "stela_id": 0, "box": [...], "prices": [{"box": [...], "text": "47.20", "ocr_conf": 0.99, "valid": true}]}],
  "timings_ms": {"stage1": 21.4, "stage2": 18.0, "ocr": 9.6, "total": 55.3}}}
```

Из Python:

```python
import cv2
from azs_prices import PriceReader
reader = PriceReader.from_config("config.yaml", modes=("cascade",))
result = reader.read(cv2.imread("photo.jpg"))
print(result.price_values())
```

## Сквозная оценка

```bash
# 1) заготовка эталона: пайплайн проставляет цены, вы исправляете CSV по картинкам из data/review
python scripts/make_gt_template.py data/test_photos --out data/gt_prices.csv
# 2) метрики «фото → список цен» для обеих схем
python scripts/eval_e2e.py --images data/test_photos --gt data/gt_prices.csv --modes cascade single
```

Метрики: доля фото с полностью верным списком цен, доля фото с верным числом цен, Precision/Recall/F1 по ценам
(сравнение мультимножеств, числовое: `47.2 == 47.20`), время на кадр. Результат — `results/e2e/e2e_table.md`.

## Целевое устройство

```bash
python scripts/export_onnx.py --detectors     # YOLO → ONNX
python scripts/benchmark.py samples/ --device cpu   # время по этапам на текущем устройстве
```

Экспорт PARSeq в ONNX (`--parseq`) экспериментальный: используется однопроходное декодирование, поэтому
точность нужно перепроверить. Время и память необходимо измерять на самом устройстве.

## Структура

| Путь | Содержимое |
|---|---|
| `azs_prices/` | пакет: детекторы, OCR, пайплайн, метрики, визуализация |
| `config.yaml` | веса, пороги, разрешения, поля вырезок |
| `scripts/` | `predict`, `make_gt_template`, `eval_e2e`, `download_weights`, `export_onnx`, `benchmark` |
| `app.py` | демо Gradio (для Hugging Face Space) |
| `tests/` | тесты логики каскада на заглушках (`pytest`, веса не нужны) |
| `notebooks/` | ноутбуки обучения и подготовки данных ([notebooks/README.md](notebooks/README.md)) |
| `results/` | `ocr/` — сравнение OCR-моделей (таблицы 7 и 8 отчёта); `detectors/` — метрики детекторов (таблицы 5 и 6) |
| `data/` | разметка реальных вырезок `real_review.jsonl`, описание наборов данных |
| `docs/` | архитектура, воспроизведение экспериментов |

## Результаты

Метрики на тестовой части (подробнее — таблицы 5–8 отчёта, файлы в `results/`):

| Модель | mAP50 | Примечание |
|---|---|---|
| Ступень 1 (стела, табло) | 0,9387 | `results/detectors/stage1_test_metrics.json` |
| Ступень 2 (цена на табло) | 0,9441 | `results/detectors/stage2_test_metrics.json` |
| Однопроходная (3 класса) | 0,9122 | `results/detectors/single3_test_metrics.json` |

Верное число цен на табло среди всех эталонных: каскад 0,5313, однопроходная модель 0,5863.
OCR на реальных вырезках: PARSeq дообученный — exact match 0,9048 (19 из 21 вырезки); малый тест, интерпретировать осторожно
(`results/ocr/`). Сквозная оценка «фото → список цен» — `scripts/eval_e2e.py`.

## Данные и веса

* Веса детекторов и OCR: GitHub Releases / Hugging Face (ссылки в `weights/manifest.json`, инструкция — [weights/README.md](weights/README.md)); запасной вариант — Google Drive.
* Набор с рамками трёх классов: Roboflow, проект `ocr_gas_stations` (workspace `artemkas-workspace-ezfqj`).
* Вырезки цен и разметка: Kaggle (см. [data/README.md](data/README.md)).

## Ограничения

* Классы детектора не различают вид топлива: пайплайн возвращает цены в порядке чтения, но не «АИ-95 — 55,40».
* Качество OCR на реальных вырезках измерялось на малом тесте (см. отчёт, раздел 3.4); сквозная оценка требует эталона из `make_gt_template.py`.
* Задержки в отчёте измерены в среде эксперимента, не на целевом устройстве.

## Лицензии и данные

* Код проекта — укажите лицензию по своему выбору (файл `LICENSE`).
* Зависимости имеют собственные условия: **Ultralytics (YOLO) распространяется под AGPL-3.0**, PARSeq — Apache-2.0.
  Если вы публикуете веса и код, учитывайте это (для коммерческого использования у Ultralytics есть отдельная лицензия).
* Датасеты (Roboflow, Kaggle) и фотографии могут иметь свои условия использования; в репозиторий изображения не входят.
