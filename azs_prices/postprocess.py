"""Нормализация и проверка строки цены (та же логика, что в ноутбуке обучения OCR)."""
from __future__ import annotations

import math
import re
from decimal import Decimal, InvalidOperation
from typing import Iterable

CHARSET = "0123456789."
# Цифры марки топлива, напечатанные рядом с ценой, иногда попадают в OCR-строку.
DEFAULT_FUEL_GRADE_PREFIXES = ("92", "95", "98")
_PRICE_ONLY_RE = re.compile(r"^\d{1,3}\.\d{2}$")


def canon(value) -> str:
    """Строка из цифр и одной десятичной точки (запятая → точка)."""
    text = str(value if value is not None else "").strip().replace(",", ".")
    text = re.sub(r"[^0-9.]", "", text)
    if text.count(".") > 1:
        parts = text.split(".")
        text = "".join(parts[:-1]) + "." + parts[-1]
    return text


def valid_price(value) -> bool:
    text = canon(value)
    if not text or not re.fullmatch(r"\d+(?:\.\d+)?", text):
        return False
    try:
        number = float(text)
        return math.isfinite(number) and number > 0
    except (TypeError, ValueError):
        return False


def strip_fuel_grade(raw_text: str, prefixes: Iterable[str] = DEFAULT_FUEL_GRADE_PREFIXES) -> str:
    """Убирает префикс марки (92/95/98), только если остаток — цена формата NN.NN."""
    raw = canon(raw_text)
    if len(raw) >= 7:
        for grade in prefixes:
            if raw.startswith(grade):
                cand = raw[len(grade):]
                if _PRICE_ONLY_RE.fullmatch(cand) and valid_price(cand):
                    return cand
    return raw


def clean_price(raw_text: str, prefixes: Iterable[str] = DEFAULT_FUEL_GRADE_PREFIXES):
    """Возвращает (строка_цены, валидна_ли)."""
    text = strip_fuel_grade(raw_text, prefixes)
    return text, valid_price(text)


def norm_price(value) -> str:
    """Числовая нормализация для сравнения («47.2» == «47.20»). Пустая строка, если не число."""
    try:
        return str(Decimal(canon(value)).normalize())
    except (InvalidOperation, ValueError):
        return ""
