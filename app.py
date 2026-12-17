"""Демо (Gradio / Hugging Face Space): загрузить фото → рамки и цены.  python app.py"""
import cv2
import gradio as gr

from azs_prices import PriceReader
from azs_prices.viz import draw

reader = PriceReader.from_config("config.yaml", modes=("cascade", "single"))


def run(image, mode):
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    res = reader.read(bgr, mode)
    return cv2.cvtColor(draw(bgr, res), cv2.COLOR_BGR2RGB), res.to_dict()


gr.Interface(
    run,
    [gr.Image(type="numpy", label="Фото АЗС"), gr.Radio(["cascade", "single"], value="cascade", label="Схема")],
    [gr.Image(label="Результат"), gr.JSON(label="JSON")],
    title="Распознавание цен на стелах АЗС",
).launch()
