"""Two-requirement selection does not imply that either fact is supported."""

from __future__ import annotations

from typing import Any

import pytest

from torenia.evaluation.predict import Record
from torenia.relevance import records
from torenia.selection import select

NEEDS = ["開館年", "所在地"]


def doc(uid: str, text: str | None = None, source: str = "archive") -> Record:
    return dict(id=uid, text=text or uid, source=source, title="資料館", private="not for the model")


def test_select_uses_unmodified_relevance_input_and_collapses_only_exact_repeats() -> None:
    passages = [doc("a"), doc("copy", "a"), doc("b"), doc("c", "a", "another")]
    calls = []

    def predict(r: Record) -> float:
        calls.append(r)
        return 0.9 if (r["input"]["state"]["question"], r["id"]) in [(NEEDS[0], "c"), (NEEDS[1], "b")] else 0.1

    result = select(NEEDS, passages, predict)
    assert result["requirements"] == tuple(NEEDS)
    assert result["leaders"] == ("c", "b")
    assert result["selected"] == ["c", "b"]
    assert result["candidates"][0] == dict(id="a", original_rank=1, scores=(0.1, 0.1), duplicate_ids=["copy"])
    assert result["candidates"][1]["original_rank"] == 3
    assert calls == [r for q in NEEDS for r in records(q, passages) if r["id"] != "copy"]
    assert select(NEEDS[::-1], passages, predict)["selected"] == ["b", "c"]


def test_shared_leader_uses_sum_and_stable_ties() -> None:
    scores = iter([0.9, 0.8, 0.6, 0.9, 0.1, 0.6])
    docs = [doc(x) for x in "abc"]
    result = select(NEEDS, docs, lambda _: next(scores))
    assert result["selected"] == ["a", "c"]
    assert result["leaders"] == ("a", "a")
    assert select(NEEDS, docs, lambda _: 0.0)["selected"] == ["a", "b"]
    assert select(NEEDS, docs[::-1], lambda _: 0.0)["selected"] == ["c", "b"]
    assert select(NEEDS, [doc("a"), doc("b", "a")], lambda _: 0.0)["selected"] == ["a"]
    assert select(NEEDS, [], lambda _: pytest.fail()) == dict(
        requirements=tuple(NEEDS), leaders=(None, None), selected=[], candidates=[]
    )


@pytest.mark.parametrize("needs", ["ab", [], ["a"], ["a", " "], ["a", " a "], ["a", None], ["a", "b", "c"]])
def test_malformed_requirements_fail_before_calls(needs: Any) -> None:
    with pytest.raises(ValueError):
        select(needs, [], lambda _: pytest.fail())


@pytest.mark.parametrize("docs", [[doc("x"), doc("x")], [doc("a"), doc("b", " ")], {}, None])
def test_bad_passages_fail_before_calls(docs: Any) -> None:
    with pytest.raises(ValueError):
        select(NEEDS, docs, lambda _: pytest.fail())


@pytest.mark.parametrize("bad", [True, None, float("nan"), float("inf"), 1.1, -0.1, "0.5", [0.9]])
def test_invalid_scalar_never_returns_partial_result(bad: Any) -> None:
    scores = iter([0.5, bad])
    with pytest.raises(ValueError):
        select(NEEDS, [doc("a")], lambda _: next(scores))


def test_second_requirement_length_error_propagates_without_truncation() -> None:
    long_query = "開館日" * 3000
    seen = []

    def predict(r: Record) -> float:
        question = r["input"]["state"]["question"]
        seen.append(question)
        if len(question) > 2048:
            raise ValueError("over budget")
        return 0.2

    with pytest.raises(ValueError, match="over budget"):
        select(["開館年", long_query], [doc("a")], predict)
    assert seen == ["開館年", long_query]
