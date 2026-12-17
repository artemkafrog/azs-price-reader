# Воспроизведение экспериментов

Порядок соответствует главам 2–3 отчёта.

1. **Данные.** Roboflow `ocr_gas_stations` (три класса). Синтетика: CUT (день→ночь, ясно→дождь), туман и офлайн-аугментации
   Albumentations — ноутбуки из `notebooks/` (раздел 2.4). Состав: `docs/` и таблицы 2–4 отчёта.
2. **Полуавтоматическая разметка** `one_price` (раздел 2.3, три раунда, CVAT) — ноутбук разметки.
3. **Детекторы** (раздел 2.5): ступень 1 (640), ступень 2 (вырезки табло, 640), однопроходная (1280, батч 3).
   Веса: `stage1_best.pt`, `stage2_best.pt`, `single3_best.pt`; метрики — `*_test_metrics.json`, сквозное сравнение — `cascade_eval.json`, `single_eval.json`.
4. **OCR** (раздел 2.6): `notebooks/ocr_training.ipynb` — PARSeq, EasyOCR, PaddleOCR, MRNet-S/M; результаты в `results/ocr/`.
5. **Сквозная оценка**: `scripts/eval_e2e.py` (см. README).

Примечание: Kaggle-Output хранится до пересоздания ноутбука — скачайте `ocr_train/` (веса `*/best.pt`, `results.json`, `preds_*.csv`, `real_review.jsonl`) заранее.
