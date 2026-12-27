"""Public single-source review contract."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any
from urllib.request import Request

import pytest

from torenia.evaluation import predict
from torenia.review import prioritize, records


def item(uid: str) -> dict[str, Any]:
    return dict(
        id=uid, question="開館年は？", claim="1987年に開館した。", source="example.org", excerpts=["沿革", "1987年開館"]
    )


def test_split_example_retains_scope_and_only_scores_stated_claims() -> None:
    path = Path(__file__).resolve().parents[1] / "examples/review_claims.json"
    items = json.loads(path.read_text(encoding="utf-8"))["claims"]
    rows = records(items)
    assert [row["id"] for row in rows] == ["workshop-method", "workshop-deadline"]
    method, deadline = [row["input"]["state"] for row in rows]
    for state in (method, deadline):
        assert state["question"] == "青谷工房の夜間枠の予約方法、締切、変更手数料は？"
        assert state["claim"].startswith("2026年度、青谷工房の会員向け夜間枠（休館日を除く）")
        assert "手数料" not in state["claim"]
        assert state["evidence"][0]["text"] == "青谷工房 2026年度 会員向け夜間枠（休館日を除く）"
    assert "ウェブ" in method["claim"]
    assert "前日17時" in deadline["claim"]
    assert deadline["evidence"][1]["text"] == "予約締切は前日"


def test_review_order_and_schema() -> None:
    rows = [item(i) for i in "abc"]
    rows[-1]["excerpts"] = ["沿革"]
    inputs = records(rows)
    x = inputs[0]["input"]
    assert x["type"] == "choice"
    assert [o["label"] for o in x["options"]] == ["support", "refute", "unknown"]
    assert x["state"] == {
        "question": "開館年は？",
        "claim": "1987年に開館した。",
        "evidence": [
            dict(number=1, source="example.org", text="沿革"),
            dict(number=2, source="example.org", text="1987年開館"),
        ],
    }
    assert len(inputs[2]["input"]["state"]["evidence"]) == 1
    scores = iter([[1.0, 0.0, 0.0], [0.1, 0.9, 0.0], [0.1, 0.0, 0.9]])
    assert prioritize(rows, lambda r: next(scores)) == [
        dict(id="b", original_rank=2, support_score=0.1),
        dict(id="c", original_rank=3, support_score=0.1),
        dict(id="a", original_rank=1, support_score=1.0),
    ]


@pytest.mark.parametrize(
    "bad",
    [
        [],
        [item("a"), item("a")],
        [{}],
        [item("")],
        *[
            [item("a"), dict(item("b"), **{k: v})]
            for k, v in [
                ("source", None),
                ("source", " "),
                ("claim", ""),
                ("question", ""),
                ("excerpts", []),
                ("excerpts", "x"),
                ("excerpts", ["a", "b", "c"]),
                ("excerpts", ["a", " "]),
                ("excerpts", [None]),
            ]
        ],
    ],
)
def test_validate_batch_before_scoring(bad: list[dict[str, Any]]) -> None:
    with pytest.raises(ValueError):
        prioritize(bad, lambda _: pytest.fail("unexpected inference"))


@pytest.mark.parametrize("bad", [0.2, [True, 0, 0], [0.3, 0.7], [0.5, 0.3, 0.3], [1, -0.1, 0.1], [0, 0, float("nan")]])
def test_invalid_score(bad: Any) -> None:
    with pytest.raises(ValueError):
        prioritize([item("x")], lambda _: bad)


def test_server_labels_and_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    probs: dict[str, Any] = dict(unknown=0.2, refute=0.1, support=0.7)

    def reply(req: Request, timeout: int) -> io.BytesIO:
        assert isinstance(req.data, bytes)
        q = json.loads(req.data)["questions"]["q"]
        assert q["type"] == "choice" and list(q["criteria"]) == ["support", "refute", "unknown"]
        return io.BytesIO(
            json.dumps(dict(usage=dict(input_tokens=2048), answers=dict(q=dict(probabilities=probs)))).encode()
        )

    monkeypatch.setattr(predict, "urlopen", reply)
    r = records([item("x")])[0]
    assert predict.ask("http://localhost", r, max_tokens=2048) == [0.7, 0.1, 0.2]
    with pytest.raises(ValueError, match="length"):
        predict.ask("http://localhost", r, max_tokens=2047)
    for bad in [dict(probs, support=True), dict(probs, other=0), dict(support=1)]:
        probs = bad
        with pytest.raises(ValueError, match="unexpected"):
            predict.ask("http://localhost", r, max_tokens=2048)
