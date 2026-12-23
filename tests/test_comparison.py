import hashlib
from dataclasses import replace
from fractions import Fraction

import pytest

from torenia.evaluation.refine.recheck.comparison import Fact, amount, compare, locate, review_pair

A = Fact("南塔", "高さ", "length", "120m", ("2020年",))
B = Fact("北塔", "高さ", "length", "0.1km")
TEXT = "別の棟" + "。" * 500 + "南塔 2020年 高さ１２０ ｍ。北塔 高さ0.1km。"


def source(text: str) -> dict[str, str]:
    url = "https://example.org/doc"
    return dict(url=url, final=url, text_sha256=hashlib.sha256(text.encode()).hexdigest())


def test_convert() -> None:
    assert compare(A, B) == 1
    assert compare(B, replace(A, value="10,000cm")) == 0
    assert amount("1時間2分03秒", "time") == 3723
    assert amount("0.031kg", "mass") == 31
    assert amount("1.25m", "length") == Fraction(5, 4)
    assert amount("2024-02-29", "date") == amount("2024年2月29日", "date")
    for v in ("-1m", "10", "1.2kg", "12,34m", "3〜5m", "約12m"):
        with pytest.raises(ValueError):
            amount(v, "length")
    with pytest.raises(ValueError):
        amount("2023年2月29日", "date")
    with pytest.raises(ValueError):
        compare(A, replace(B, attribute="標高"))
    with pytest.raises(ValueError):
        compare(A, A)


def test_locate() -> None:
    (w,) = locate("site:example.org", A, source(TEXT), TEXT)
    assert TEXT[w.start : w.end] == w.text and TEXT[w.value_start : w.value_end] == "１２０ ｍ"
    for t in (
        "南塔 高さ120m",
        "南塔 2020年 高さ1120m",
        "南塔 2020年 高さ120mm",
        "南塔 2020年 高さ\f120m",
        "南塔 2020年 高さ-120m",
    ):
        assert not locate("塔", A, source(t), t)
    with pytest.raises(ValueError):
        locate("塔", A, source(TEXT), TEXT + " ")
    with pytest.raises(ValueError):
        locate("site:elsewhere.org", A, source(TEXT), TEXT)
    with pytest.raises(ValueError):
        locate("塔", A, source(TEXT), TEXT, aliases=("",))
    t = "凡例\f高さ" + "。" * 350 + "北塔 0.1km"
    assert locate("塔", B, source(t), t)[0].page == 2
    t = "高さ\f北塔 0.1km"
    assert not locate("塔", B, source(t), t)


def test_bind() -> None:
    cited = frozenset({source(TEXT)["url"]})
    a, b = (locate("塔", f, source(TEXT), TEXT) for f in (A, B))
    assert review_pair(A, B, 1, cited=cited, support=(True, None), witnesses=(a, b))["status"] == "review"
    assert review_pair(A, B, 1, cited=cited, support=(True, True), witnesses=(a, []))["missing"] == [1]
    assert review_pair(A, B, 1, cited=cited, support=(True, True), witnesses=(a, b))["status"] == "consistent"
    assert review_pair(A, B, -1, cited=cited, support=(True, True), witnesses=(a, b))["status"] == "inconsistent"
    with pytest.raises(ValueError):
        review_pair(A, B, 1, cited=cited, support=(True, True), witnesses=(b, a))
    with pytest.raises(ValueError):
        review_pair(
            A, B, 1, cited=cited, support=(True, True), witnesses=([replace(a[0], value_end=a[0].value_end - 1)], b)
        )
    assert review_pair(A, B, 1, cited=frozenset(), support=(True, True), witnesses=(a, b))["uncited"] == [0, 1]
    with pytest.raises(ValueError):
        amount("12 34m", "length")
