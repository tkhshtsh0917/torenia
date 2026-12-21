from typing import Any

import pytest

from torenia.evaluation.paired import difference, summarize
from torenia.evaluation.research.journal import key


def pair(uid: str) -> tuple[dict[str, Any], dict[str, Any]]:
    q = {"id": uid, "question": "Question " + uid}
    arm = dict(initial="first", answered=True, correct=True, supported=False, rounds=2, delegated=0, usd=0.1, seconds=2)
    return q, dict(id=uid, question_hash=key(q), cluster=uid, baseline=arm, candidate=dict(arm, supported=True))


def test_paired_limits() -> None:
    tied = difference(0, 0, 264)
    assert tied["p_two_sided"] == 1
    assert tied["upper95"] == pytest.approx(1 - 0.025 ** (1 / 264))
    assert tied["ci95"][0] < 0 < tied["ci95"][1]
    assert difference(6, 0, 88)["p_two_sided"] == pytest.approx(2 / 64)
    x, y = difference(5, 3, 88), difference(3, 5, 88)
    assert x["upper95"] == -y["lower95"]
    assert x["p_two_sided"] == pytest.approx(186 / 256)
    assert x["delta"] == pytest.approx(2 / 88)
    with pytest.raises(ValueError):
        difference(5, 3, 7)


def test_abstentions_and_citation_failures() -> None:
    a, x = pair("a")
    b, y = pair("b")
    y["candidate"].update(answered=False, correct=False, supported=False)
    y["baseline"].update(correct=False)
    result = summarize([a, b], [x, y])
    assert result["comparisons"]["complete"]["delta"] == 0.5
    assert result["comparisons"]["early_wrong"]["delta"] == -0.5
    assert result["totals"]["candidate"]["accuracy_when_answered"] == 1
    assert result["totals"]["candidate"]["answered"] == 1
    assert result["totals"]["baseline"]["searches"] == 4


@pytest.mark.parametrize(
    "change",
    [
        {"answered": False},
        {"supported": None},
        {"correct": 1},
        {"initial": "other"},
        {"rounds": 4},
        {"usd": -1},
        {"delegated": 3},
        {"seconds": float("nan")},
    ],
)
def test_bad_judgments(change: dict[str, Any]) -> None:
    q, r = pair("a")
    r["candidate"].update(change)
    with pytest.raises(ValueError):
        summarize([q], [r])


def test_matched_pairs() -> None:
    a, x = pair("a")
    b, y = pair("b")
    for bad in [[x], [y, x], [x, x], [x, dict(y, cluster=" A")], [x, dict(y, question_hash="bad")]]:
        with pytest.raises(ValueError):
            summarize([a, b], bad)
