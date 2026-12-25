"""Check partial answers against every complete labeling of small candidate pools."""

from __future__ import annotations

import json
from itertools import combinations, product
from typing import Any

import pytest

from torenia.evaluation.ranking_diff import Ranking, compare, snapshot
from torenia.relevance import rank


def sample(order: str = "abcd", **changes: Any) -> Ranking:
    docs = [dict(id=i, title="タイトル", text="資料" + i, source="図書館") for i in sorted(order)]
    hits = rank("休館日は？", docs, lambda row: 1 / (order.index(row["id"]) + 1))
    raw = dict(
        question_id="q",
        version="v1",
        model_id=order,
        instruction="曜日の明記",
        question="休館日は？",
        passages=docs,
        hits=hits,
    )
    return snapshot(**(raw | changes))


def test_correction_withdrawal_and_shared_positive() -> None:
    a, b = sample(), sample("dbca")
    assert compare(a, b, k=3)["needed_ids"] == ["a", "d"]
    labels: dict[str, int | None] = {"a": 1, "d": 0}
    votes = {"scope": a.scope, "labels": labels}

    def check() -> dict[str, Any]:
        return compare(a, b, k=3, judgments=votes)

    assert check()["delta"] == [-1, -1]
    assert check()["new_zero"] == [0, 1]
    assert check()["needed_ids"] == ["b"]
    labels["b"] = 0
    assert check()["needed_ids"] == ["c"]
    labels["c"] = 0
    assert check()["new_zero"] == [1, 1]
    assert check()["lost_ids"] == ["a"] and check()["complete"]
    labels["b"] = None
    assert not check()["complete"] and check()["needed_ids"] == ["b"]
    labels["d"] = 1
    assert check()["complete"] and check()["delta"] == [0, 0]
    assert check()["added_ids"] == ["d"] and check()["lost_ids"] == ["a"]
    labels["a"] = 0
    assert check()["rescued"] == [0, 1] and check()["needed_ids"] == ["b"]
    labels["b"] = 1
    assert check()["rescued"] == [0, 0] and check()["complete"]
    assert labels == {"a": 0, "b": 1, "c": 0, "d": 1}


def test_ties_input_order_and_unjudged_common_passages() -> None:
    hits = [dict(original_rank=n, id=x, score=-3.5) for n, x in enumerate("abcd", 1)]
    a = sample(hits=hits[::-1])
    hits[0]["score"] = 8
    assert a.order == tuple("abcd")
    result = compare(a, sample("bacd"), k=2)
    assert result["complete"] and result["delta"] == [0, 0] and not result["needed_ids"]
    assert result == json.loads(json.dumps(result))
    assert compare(a, sample("bacd"), k=1)["delta"] == [-1, 1]


def test_pending_review_resumes_without_repeating_judgments() -> None:
    old, new = sample("abcdef"), sample("fbcdea")
    labels: dict[str, int | None] = {}
    sheet = {"scope": old.scope, "labels": labels}
    for uid, label in [("a", 1), ("f", 0), ("b", 0), ("c", 1)]:
        report = compare(old, new, k=5, judgments=sheet)
        assert not report["complete"] and report["needed_ids"][0] == uid
        labels[uid] = None
        assert compare(old, new, k=5, judgments=sheet) == report
        labels[uid] = label
    final = compare(old, new, k=5, judgments=sheet)
    assert final["complete"] and final["needed_ids"] == []
    assert final["delta"] == [-1, -1] and final["new_zero"] == [0, 0]


def test_finite_builtin_scores() -> None:
    hits = [dict(original_rank=n, id=x, score=10**400 + n) for n, x in enumerate("abcd", 1)]
    assert sample(hits=hits).order == tuple("dcba")
    for invalid in (True, float("inf"), float("nan"), "0.4"):
        with pytest.raises(ValueError, match="finite"):
            sample(hits=[{**hits[0], "score": invalid}, *hits[1:]])


def test_never_mix_snapshots_or_votes() -> None:
    a = sample()
    for field in ("version", "instruction", "question", "question_id"):
        with pytest.raises(ValueError):
            compare(a, sample(**{field: "changed"}), k=2)
    docs = [dict(id=x, source="図書館", text="資料" + x, title="タイトル") for x in "abcd"]
    for key in ("text", "source", "title"):
        with pytest.raises(ValueError):
            compare(a, sample(passages=[*docs[:-1], {**docs[-1], key: "changed"}]), k=2)
    with pytest.raises(ValueError):
        sample(passages=docs[::-1])
    with pytest.raises(ValueError):
        sample(passages=docs[:-1])
    with pytest.raises(ValueError):
        sample(passages=[*docs[:-1], docs[0]])
    reversed_rank = rank("休館日は？", docs[::-1], lambda row: 0.3)
    with pytest.raises(ValueError):
        compare(a, sample(passages=docs[::-1], hits=reversed_rank), k=2)
    for bad in (True, 0, 5, 1.0, None):
        with pytest.raises(ValueError):
            compare(a, a, k=bad)  # type: ignore[arg-type]
    for labels in [{"x": 1}, {"a": True}, {"a": 2}, {"a": 0.5}, ["a"], None]:
        with pytest.raises(ValueError):
            compare(a, a, k=2, judgments={"scope": a.scope, "labels": labels})
    wrong: dict[str, Any]
    for wrong in (
        {"scope": sample(version="v2").scope, "labels": {"a": 1}},
        {"labels": {}},
        {"scope": a.scope, "labels": {}, "extra": 1},
    ):
        with pytest.raises(ValueError):
            compare(a, a, k=2, judgments=wrong)


def test_bounds_exhaustive() -> None:
    ids = "abcd"
    for k in range(1, 5):
        for u, v in product(combinations(ids, k), repeat=2):
            left, right = set(u), set(v)
            a, b = (sample("".join(sorted(group)) + "".join(sorted(set(ids) - group))) for group in [left, right])
            for values in product([0, 1, None], repeat=len(ids)):
                labels = dict(zip(ids, values, strict=True))
                result = compare(a, b, k=k, judgments={"scope": a.scope, "labels": labels})
                missing = [i for i in ids if labels[i] is None]
                possible = []
                for bits in product([0, 1], repeat=len(missing)):
                    truth = labels | dict(zip(missing, bits, strict=True))
                    old = {i for i in left if truth[i]}
                    new = {i for i in right if truth[i]}
                    possible.append((len(new) - len(old), int(bool(old) and not new), int(bool(new) and not old)))
                for field, col in zip(("delta", "new_zero", "rescued"), zip(*possible, strict=True), strict=True):
                    assert result[field] == [min(col), max(col)]
                assert result["complete"] == (len(set(possible)) == 1) == (not result["needed_ids"])
                assert set(result["needed_ids"]) <= set(missing) & (left | right)
                assert result["added_ids"] == sorted(i for i in right - left if labels[i])
                assert result["lost_ids"] == sorted(i for i in left - right if labels[i])
