"""Delayed feedback and accounting for the experimental review scheduler."""

import json
from dataclasses import replace
from itertools import product
from typing import Any

import pytest

from torenia.evaluation.review_budget import Event, Ranking, ReviewSession, Verdict
from torenia.relevance import INSTRUCTION, rank


def ranking(q: str, score: float, size: int = 8) -> Ranking:
    passages = [dict(id=str(i + 1), source="", title="", text="文") for i in range(size)]
    return Ranking(q, "4B@v1/Q8", INSTRUCTION, rank("質問", passages, lambda _: score))


LOW = ranking("z", 0.1)
HIGH = ranking("a", 0.9)
PAIR = [LOW, HIGH]


def finish(session: ReviewSession, verdict: Verdict = "irrelevant") -> list[tuple[str, str]]:
    seen = []
    while (pair := session.next_pair) is not None:
        seen.append(pair)
        session.record(Event(*pair, verdict))
    return seen


@pytest.mark.parametrize(
    ("first", "save", "counts"),
    [("relevant", False, (2, 6)), ("relevant", True, (2, 5)), ("unsure", False, (4, 4)), ("irrelevant", True, (4, 4))],
)
def test_restart_after_confirmation(first: Verdict, save: bool, counts: tuple[int, int]) -> None:
    session = ReviewSession("batch", PAIR, save_half=save)
    assert session.next_pair == ("z", "1")
    session.record(Event("z", "1", first))
    log = json.loads(json.dumps(session.snapshot()))
    restored = ReviewSession.resume("batch", [HIGH, replace(LOW, hits=LOW.hits[::-1])], log, save_half=save)
    assert finish(session) == finish(restored)
    assert session.audit() == restored.audit()
    assert session.budget == 8 and session.reviewed == sum(counts)
    assert not session.unfunded
    for name, expected in zip(["z", "a"], counts, strict=True):
        assert len(session.audit()["questions"][name]["latest"]) == expected


def test_reopen_before_spending_and_after_spending() -> None:
    session = ReviewSession("batch", PAIR)
    session.record(Event("z", "1", "relevant"))
    session.record(Event("z", "2", "unsure"))
    session.record(Event("a", "1", "irrelevant"))
    session.record(Event("z", "1", "unsure", 1))
    assert session.reviewed == 3
    assert finish(session) == [("z", "3"), ("z", "4"), ("a", "2"), ("a", "3"), ("a", "4")]
    assert not session.unfunded
    session.record(Event("z", "1", "relevant", 4))
    assert session.next_pair is None and session.reviewed == 8

    session = ReviewSession("batch", PAIR)
    session.record(Event("z", "1", "relevant"))
    finish(session)
    session.record(Event("z", "1", "irrelevant", 1))
    assert session.next_pair is None
    assert session.unfunded == (("z", "3"), ("z", "4"))
    assert ReviewSession.resume("batch", PAIR, session.snapshot()).audit() == session.audit()
    session.record(Event("z", "1", "relevant", 9))
    assert not session.unfunded and session.reviewed == 8


def test_partial_spend_and_other_donor() -> None:
    session = ReviewSession("batch", [*PAIR, ranking("y", 0.2)])
    # With two donors the only recipient can receive four extra slots.
    for q in ("y", "z"):
        session.record(Event(q, "1", "relevant"))
        session.record(Event(q, "2", "unsure"))
    for i in range(1, 6):
        session.record(Event("a", str(i), "irrelevant"))
    session.record(Event("y", "1", "unsure", 1))
    assert finish(session) == [("y", "3"), ("y", "4"), ("a", "6")]
    assert not session.unfunded and session.reviewed == session.budget == 12


def test_reject_invalid_events_without_changing_state() -> None:
    session = ReviewSession("batch", PAIR)
    first = Event("z", "1", "relevant")
    session.record(first)
    session.record(replace(first, verdict="unsure", revises=1))
    log = session.snapshot()
    invalid: Any = "maybe"
    for event in (
        first,
        replace(first, revises=1),
        replace(first, revises=True),
        replace(first, passage_id="3"),
        Event("z", "2", invalid),
    ):
        with pytest.raises(ValueError):
            session.record(event)
        assert session.snapshot() == log
    assert session.next_pair == ("z", "2")
    with pytest.raises(ValueError):
        ReviewSession.resume("batch", PAIR, dict(log, events=log["events"][:1]))
    with pytest.raises(ValueError):
        ReviewSession.resume("batch", PAIR, log, save_half=True)
    with pytest.raises(ValueError):
        ReviewSession.resume("other", PAIR, log)
    with pytest.raises(ValueError):
        ReviewSession.resume("batch", [LOW, ranking("a", 0.8)], log)


def test_batch_and_input_integrity() -> None:
    for batch in (
        [],
        [LOW, LOW],
        [replace(LOW, hits=[])],
        [LOW, replace(HIGH, instruction="other")],
        [LOW, replace(HIGH, model_id="other")],
    ):
        with pytest.raises(ValueError):
            ReviewSession("batch", batch)
    for edit in (
        dict(id="2"),
        dict(id=" "),
        dict(original_rank=2),
        dict(original_rank=True),
        dict(score=True),
        dict(score=float("nan")),
        dict(score=float("inf")),
    ):
        with pytest.raises(ValueError):
            ReviewSession("batch", [replace(LOW, hits=[{**LOW.hits[0], **edit}, *LOW.hits[1:]])])


def test_exhaustive_small_batches() -> None:
    # Assign every combination of three verdicts to the six candidates, including
    # unobserved ones. The next request can depend only on the observed prefix.
    values: tuple[Verdict, ...] = ("relevant", "irrelevant", "unsure")
    rankings = [ranking("z", 0.2, 3), ranking("a", 0.2, 3)]
    assert finish(ReviewSession("one", [ranking("x", 0.0, 1)])) == [("x", "1")]
    keys = [(q, i) for q in "za" for i in "123"]
    for save in (True, False):
        expected: dict[tuple[Event, ...], tuple[str, str] | None] = {}
        for labels in product(values, repeat=6):
            truth = dict(zip(keys, labels, strict=True))
            session = ReviewSession("ties", rankings, save_half=save)
            history: list[Event] = []
            while True:
                pair = session.next_pair
                assert expected.setdefault(tuple(history), pair) == pair
                if pair is None:
                    break
                event = Event(*pair, truth[pair])
                history.append(event)
                session.record(event)
            selected = {(e.question_id, e.passage_id) for e in history}
            assert len(selected) == len(history) == session.reviewed <= session.budget
            assert not session.unfunded
            assert len(selected) == 4 - int(save and labels[0] == "relevant")
            for q in "za":
                baseline = {(q, "1"), (q, "2")}
                if not baseline <= selected:
                    assert any(truth[k] == "relevant" for k in baseline & selected)
