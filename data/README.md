# Данные

* **Roboflow** — проект `ocr_gas_stations` (workspace `artemkas-workspace-ezfqj`), версия 5: 19 953 фото, классы `stela`, `price_board`, `one_price`, формат YOLO.
* **Kaggle** — набор с вырезками цен и разметкой (`real_review.jsonl`, `manual_real_images.jsonl`) и синтетический набор цен (`labels_all.csv`).
* `real_review.jsonl` — ручная разметка реальных вырезок (поля `wid`, `text`, `kind`); `wid` вида `<кадр>__p<номер цены>`.
* `gt_prices.csv` (создаёте вы) — эталон сквозной оценки: `image,prices`, значения через «;».
* `test_photos/` — фотографии для сквозной оценки (в git не кладутся). Берите кадры из **test**-части (группы кадров, не использованные в обучении).
