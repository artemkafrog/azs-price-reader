from __future__ import annotations

import cv2
import numpy as np

COL = {"stela": (255, 160, 0), "board": (0, 200, 0), "price": (0, 0, 255)}


def draw(img: np.ndarray, res) -> np.ndarray:
    out = img.copy()
    th = max(2, round(max(out.shape[:2]) / 600))
    fs = max(0.6, max(out.shape[:2]) / 1400)

    def rect(b, col):
        cv2.rectangle(out, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), col, th)

    for s in res.stelas:
        rect(s.box, COL["stela"])
    for b in res.boards:
        rect(b.box, COL["board"])
    for p in res.all_prices:
        rect(p.box, COL["price"])
        label = p.text if p.text else "?"
        x, y = int(p.box[0]), max(15, int(p.box[1]) - 6)
        cv2.putText(out, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th + 3, cv2.LINE_AA)
        cv2.putText(out, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, fs, COL["price"], th, cv2.LINE_AA)
    return out
