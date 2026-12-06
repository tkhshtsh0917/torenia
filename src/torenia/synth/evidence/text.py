"""Normalising text, so that a value is found however it is written."""

from __future__ import annotations

import re
import unicodedata


def norm(text: str) -> str:
    """NFKC-normalize and drop the thousands separators of numbers."""
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"(?<=\d),(?=\d{3})", "", text)


def core(qualifier: str) -> str:
    """The part of a qualifier that must survive rephrasing: 第5回の -> 第5回, 最終的な -> 最終的."""
    return re.sub(r"(の|な)$", "", qualifier)


def stated(value: str, body: str) -> bool:
    """Is the value in the text as a whole? 56ページ is not stated by 256ページ, nor 2600人 by 6万2600人, nor 6 by 670."""
    value = norm(value)
    return (
        re.search(r"(?<![\d万億,.])" + re.escape(value) + (r"(?!\d)" if value[-1:].isdigit() else ""), body) is not None
    )


def digits(text: str) -> set[str]:
    return set(re.findall(r"\d+", norm(text)))
