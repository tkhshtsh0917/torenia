"""How a cell of the sheet writes values and lists of words."""

from __future__ import annotations

from typing import Any


def spec_text(kind: str, spec: Any) -> str:
    """How the sheet describes the values of an attribute."""
    if kind == "date":
        return "日付（2030〜2045年）"

    if kind == "number":
        unit, low, high, step = spec
        return f"{low}〜{high}{unit}（{step}刻み）"

    if spec == "person":
        return "架空の姓（地名と同じ部品）＋名"

    return "県名＋市名＋町名" if spec == "city" else "地名＋会場名"


def joined(words: list[str] | None) -> str:
    """Words separated by 、, or a dash when there are none."""
    return "、".join(words or []) or "—"
