"""synth shape never cuts into a value that the text writes differently from its fact (１，５００円 for 1500円)."""

from __future__ import annotations

import random

from torenia.synth.evidence.text import norm
from torenia.synth.shape import shape

FACT = dict(key="汐見水族館", entity="汐見水族館", attribute="入館料", qualifier="大人の", value="1500円")
LEAD = "汐見水族館は大人の入館料を新たに定めたと発表した。"
TAIL = "館内では新しい展示の準備が進んでいる。週末には記念の催しも予定されている。"


def piece(written: str) -> dict:
    text = f"{LEAD}金額は{written}になるという。{TAIL}"
    return dict(id="p", site="茜里新聞デジタル", title="汐見水族館、入館料を改定", text=text, facts=[FACT])


def test_a_value_written_differently_stays_whole() -> None:
    for written in ["１，５００円", "1,500円", "1500円"]:
        for i in range(2000):
            out = shape(piece(written), random.Random(f"value|{written}|{i}"))
            assert "1500円" in norm(out["title"] + "\n" + out["text"]), (written, i, out["text"])


def test_a_text_norm_cannot_map_back_is_kept_whole() -> None:
    from torenia.synth.shape.text import kept, normalized

    text = "前文です。がくの値は1500円。後ろの文です。"
    assert normalized(text) is None
    assert kept(text, ["1500円"]) == (0, len(text))
    assert kept("前文です。値は１，５００円。後ろの文です。", ["1500円"]) == (5, 14)
