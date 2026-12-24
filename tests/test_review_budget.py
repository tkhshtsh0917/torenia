"""Offline comparison of saved passage rankings and judgments."""

from __future__ import annotations

import json
import random
from itertools import product
from pathlib import Path
from typing import Any

import pytest

from torenia.cli.main import main
from torenia.evaluation.review_budget import audit
from torenia.relevance import INSTRUCTION, rank

DEMO = Path(__file__).resolve().parents[1] / "examples/judged_rankings.json"


def demo() -> dict[str, Any]:
    return json.loads(DEMO.read_text(encoding="utf-8"))


def test_example_balances_gains_and_losses() -> None:
    batch = demo()
    result = audit(batch, details=True)
    assert result["budget"] == 12 and result["positives"] == 7
    policies = result["policies"]
    assert {k: (v["found"], v["lost"], v["new_zero"]) for k, v in policies.items()} == {
        "equal": (4, 0, 0),
        "score": (5, 2, 1),
        "confirmed": (5, 1, 0),
    }
    assert {m["reviewed"] for m in policies.values()} == {12}
    assert policies["confirmed"]["lost_half_or_more"] == 1
    assert policies["confirmed"]["macro_recall"] == pytest.approx((0.75 + 0.5 + 1) / 3)
    assert policies["confirmed"]["worse_rate"] == pytest.approx(1 / 3)
    details = {r["question_id"]: r for r in result["details"]}
    assert details["history"]["confirmed"]["lost_ids"] == ["3"]
    assert details["access"]["confirmed"]["added_ids"] == ["5", "6"]
    assert details["hours"]["confirmed"]["reviewed"] == 4
    assert "details" not in audit(batch)
    assert batch == demo()
    for row in batch["questions"]:
        row["hits"].reverse()
    batch["questions"].reverse()
    assert audit(batch, details=True) == result


def test_no_labels_no_recall_or_implicit_negative() -> None:
    batch = demo()
    row = batch["questions"][0]
    del row["judgments"]["1"]
    row["judgments"]["2"] = None
    result = audit(batch, details=True)
    assert result["missing"] == 2 and result["incomplete_questions"] == 1
    assert result["policies"] is None and "positive_questions" not in result
    assert result["details"] == [{"question_id": "history", "missing_ids": ["1", "2"]}]
    assert "details" not in audit(batch)
    for question in batch["questions"]:
        question["judgments"] = {key: 0 for key in question["judgments"]} | {"1": 0}
    for policy in audit(batch)["policies"].values():
        assert policy["recall"] is policy["macro_recall"] is policy["worse_rate"] is None
        assert policy["zero"] == policy["full"] == 0
        assert policy["reviews_without_positives"] == 12


def test_corrections_replay_from_the_start() -> None:
    batch = demo()
    row = batch["questions"][0]
    row["corrections"] = [dict(id="1", revision=1, previous=1, judgment=0)]
    report = audit(batch, details=True)
    assert report["corrections"] == 1
    assert report["policies"]["confirmed"] == report["policies"]["equal"]
    row["corrections"].append(dict(id="1", revision=2, previous=0, judgment=None))
    assert audit(batch)["status"] == "incomplete"
    row["corrections"].append(dict(id="1", revision=3, previous=None, judgment=1))
    assert audit(batch)["policies"] == audit(demo())["policies"]
    row["corrections"].append(row["corrections"][0])
    with pytest.raises(ValueError):
        audit(batch)


@pytest.mark.parametrize(
    "edit",
    [{"id": "missing"}, {"revision": True}, {"revision": 2}, {"previous": 0}, {"judgment": 1}, {"judgment": False}],
)
def test_reject_stale_or_invalid_corrections(edit: dict[str, Any]) -> None:
    b = demo()
    b["questions"][0]["corrections"] = [dict(id="1", revision=1, previous=1, judgment=0) | edit]
    with pytest.raises(ValueError):
        audit(b)


@pytest.mark.parametrize(
    "patch",
    [
        {"score": True},
        {"score": "0.2"},
        {"score": float("nan")},
        {"score": float("-inf")},
        {"id": "2"},
        {"id": ""},
        {"original_rank": True},
        {"original_rank": 2},
        {"original_rank": 0},
        {"model_id": "other"},
        {"instruction": "other"},
    ],
)
def test_bad_hit(patch: dict[str, Any]) -> None:
    batch = demo()
    batch["questions"][0]["hits"][0].update(patch)
    with pytest.raises(ValueError):
        audit(batch)


@pytest.mark.parametrize(
    "patch",
    [
        {"hits": []},
        {"question_id": "hours"},
        {"judgments": {"extra": 1}},
        {"judgments": {"1": True}},
        {"judgments": {"1": 1.0}},
        {"judgments": {"1": 2}},
        {"model_id": "wrong"},
    ],
)
def test_bad_question(patch: dict[str, Any]) -> None:
    b = demo()
    b["questions"][0].update(patch)
    with pytest.raises(ValueError):
        audit(b)


def test_singleton_ties_and_nesting() -> None:
    # Real rank() output includes original_rank and keeps tied passages stable.
    def question(name: str, size: int) -> dict[str, Any]:
        docs = [dict(id=str(i), source="", title="", text="文") for i in range(size)]
        return dict(
            question_id=name, hits=rank("質問", docs, lambda _: 0.5)[::-1], judgments={d["id"]: 1 for d in docs}
        )

    batch = demo() | {"instruction": INSTRUCTION, "questions": [question("Z", 3), question("A", 3), question("X", 1)]}
    result = audit(batch, details=True)
    details = result["details"]
    assert [r["confirmed"]["reviewed"] for r in details] == [3, 1, 1]
    assert details[2]["confirmed"]["lost_ids"] == ["1"]
    assert details[0]["score"]["added_ids"] == ["2"]


def test_confirmation_cannot_see_a_later_hit() -> None:
    for y in product((0, 1), repeat=6):
        batch = demo()
        row = batch["questions"][0]
        for i, v in enumerate(y, 3):
            row["judgments"][str(i)] = v
        assert audit(batch, details=True)["details"][1]["confirmed"]["reviewed"] == 2
        row["judgments"]["1"] = 0
        assert audit(batch, details=True)["details"][1]["confirmed"]["reviewed"] == 4


def test_random_ragged_batches() -> None:
    rng = random.Random(2718)
    for _ in range(200):
        batch = demo()
        for row in batch["questions"]:
            size = rng.randrange(1, 9)
            row["hits"] = row["hits"][:size]
            for hit in row["hits"]:
                hit["score"] = rng.randint(-3, 2)
            row["judgments"] = {hit["id"]: rng.choice([0, 1]) for hit in row["hits"]}
        report = audit(batch, details=True)
        base = report["policies"]["equal"]
        for key, p in report["policies"].items():
            assert p["reviewed"] == report["budget"]
            assert p["found"] == base["found"] + p["added"] - p["lost"]
            assert p["worse"] == sum(bool(r[key]["lost_ids"]) for r in report["details"])
            assert p["found"] + p["missed"] == report["positives"]
            assert p["zero"] == base["zero"] + p["new_zero"] - p["rescued"]
        assert report["policies"]["confirmed"]["new_zero"] == 0


def test_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(["audit", "rankings", "--input", str(DEMO)])
    assert json.loads(capsys.readouterr().out) == audit(demo())
    source = tmp_path / "input.json"
    output = tmp_path / "output.json"
    args = ["audit", "rankings", "--input", str(source), "--output", str(output), "--details"]
    source.write_text(
        DEMO.read_text(encoding="utf-8").replace('"batch_id":', '"batch_id":"x","batch_id":'), encoding="utf-8"
    )
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2 and "duplicate JSON key" in capsys.readouterr().err and not output.exists()
    batch = demo()
    batch["questions"][2]["judgments"] = {}
    source.write_text(json.dumps(batch), encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 1
    assert json.loads(output.read_bytes()) == audit(batch, details=True)
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2 and json.loads(output.read_bytes()) == audit(batch, details=True)


def test_mixed_pool_counts_reviews_and_keeps_private_fields_out_of_summary() -> None:
    batch = demo()
    row = batch["questions"][0]
    row["judgments"] = {uid: 0 for uid in row["judgments"]}
    result = audit(batch)
    assert result["schema"] == "torenia.review-audit.v1" and result["status"] == "complete"
    assert result["positive_questions"] == 2
    assert "instruction" not in result and row["question_id"] not in json.dumps(result)
    equal, score, confirmed = (result["policies"][key] for key in ("equal", "score", "confirmed"))
    assert equal["reviews_without_positives"] == confirmed["reviews_without_positives"] == 4
    assert score["reviews_without_positives"] == 2
    assert score["worse_rate"] == 0.5 and score["zero"] == 1
    assert confirmed["zero"] == 0 and confirmed["macro_recall"] == pytest.approx(0.625)
