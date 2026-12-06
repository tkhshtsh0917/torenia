"""The yardstick for comparing runs, and the reordered records it uses."""

from __future__ import annotations

from typing import Any

from torenia.evaluation import screen
from torenia.evaluation import stress as stress_records


def record(i: str, group: str, sufficient: bool, evidence: int = 3) -> dict[str, Any]:
    p = 1.0 if sufficient else 0.0
    items = [dict(number=n + 1, text=f"{i}-{n}") for n in range(evidence)]
    return dict(
        id=i,
        group_id=group,
        input=dict(state=dict(question="q", evidence=items)),
        target=dict(probabilities=[1 - p, p]),
        metadata=dict(kind="k"),
    )


def test_reordered_records_keep_the_evidence_and_name_their_source() -> None:
    source = record("a", "g", True, evidence=4)
    changed = stress_records.reordered(source, copies=3, seed="s")

    assert [c["id"] for c in changed] == ["a:order1", "a:order2", "a:order3"]
    orders = {tuple(e["text"] for e in c["input"]["state"]["evidence"]) for c in changed}
    assert len(orders) == 3 and tuple(f"a-{n}" for n in range(4)) not in orders

    for c in changed:
        assert [e["number"] for e in c["input"]["state"]["evidence"]] == [1, 2, 3, 4]
        assert sorted(e["text"] for e in c["input"]["state"]["evidence"]) == [f"a-{n}" for n in range(4)]
        assert c["metadata"] == dict(kind="k", stress="order", stress_of="a") and c["target"] == source["target"]

    assert changed == stress_records.reordered(source, copies=3, seed="s")
    assert stress_records.reordered(record("b", "g", True, evidence=1), copies=2, seed="s") == []
    assert len(stress_records.reordered(record("c", "g", True, evidence=2), copies=5, seed="s")) == 1


def test_margins_and_order_stability() -> None:
    rows = [
        record("a1", "a", True), record("a2", "a", True), record("a3", "a", False),
        record("b1", "b", True), record("b2", "b", False), record("b3", "b", False),
        record("c1", "c", True),
    ]  # fmt: skip
    z = dict(a1=5.0, a2=3.0, a3=-4.0, b1=1.0, b2=2.0, b3=-6.0, c1=9.0)

    # Group a: 3 - (-4) = 7. Group b: 1 - 2 = -1. Group c has no insufficient state and is left out.
    assert screen.margins(rows, z) == dict(groups=2, negative=1, p05=-1.0, median=3.0)

    changed = [dict(id=f"{i}:order1", metadata=dict(stress_of=i)) for i in ("a1", "a3", "b1")]
    moved = {"a1:order1": 4.0, "a3:order1": 0.5, "b1:order1": 1.5}
    assert screen.order_stability(changed, z, moved) == dict(records=3, flips=1, mean_abs_dz=2.0, max_abs_dz=4.5)


def test_gap_falls_back_to_the_probability() -> None:
    assert screen.gap(dict(p=0.5, z=3.0)) == 3.0
    assert screen.gap(dict(p=0.5)) == 0.0
    assert screen.gap(dict(p=1.0)) > 15 and screen.gap(dict(p=0.0)) < -15


def test_recipes_are_summarized_over_their_seeds() -> None:
    def row(false_stops: int, missed: int, negative: int) -> dict[str, Any]:
        return dict(false_stops=false_stops, missed_stops=missed, margin=dict(negative=negative, p05=1.0))

    report = {
        "base-s42": dict(last=row(1, 12, 5)),
        "base-s7": dict(last=row(9, 2, 3)),
        "soup": dict(last=row(0, 2, 1)),
    }
    summary = screen.by_recipe(report)

    assert list(summary) == ["base/last"]
    assert summary["base/last"]["false_stops_mean"] == 5.0 and summary["base/last"]["false_stops_worst"] == 9
    assert summary["base/last"]["errors_mean"] == 12.0 and summary["base/last"]["errors_worst"] == 13
    assert summary["base/last"]["order_flips_mean"] is None
