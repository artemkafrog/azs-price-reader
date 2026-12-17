"""Сквозное распознавание цен на информационных стелах АЗС: стела → табло → цена → значение."""
from .pipeline import PriceReader, Result, Board, Price, Stela  # noqa: F401

__version__ = "0.1.0"
