"""Scores of a rule against the labels, and the AUC of a score."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from .rules import Row, family


def scores(rows: list[Row], predictions: list[bool]) -> dict[str, Any]:
    """Accuracy, false stops and missed stops of stop predictions, and accuracy by kind."""
    stop = [r["label"] == "sufficient" for r in rows]

    by_kind: defaultdict[str, list[int]] = defaultdict(lambda: [0, 0])
    for r, p, s in zip(rows, predictions, stop, strict=True):
        by_kind[family(r["kind"])][0] += p == s
        by_kind[family(r["kind"])][1] += 1

    pairs = list(zip(predictions, stop, strict=True))
    if not rows:
        raise ValueError("no rows to score")

    return dict(
        accuracy=round(sum(p == s for p, s in pairs) / len(rows), 4),
        false_stops=sum(p and not s for p, s in pairs),
        missed_stops=sum(s and not p for p, s in pairs),
        by_kind={k: f"{a}/{n}" for k, (a, n) in sorted(by_kind.items())},
    )


def auc(scored: list[tuple[float, bool]]) -> float:
    """The chance that a sufficient row is scored above an insufficient one (ties count half)."""
    yes = sorted(s for s, y in scored if y)
    no = sorted(s for s, y in scored if not y)
    if not yes or not no:
        return 0.5

    wins, below, equal = 0.0, 0, 0
    for s in yes:
        while below < len(no) and no[below] < s:
            below += 1
        equal = below
        while equal < len(no) and no[equal] == s:
            equal += 1
        wins += below + (equal - below) / 2

    return wins / (len(yes) * len(no))
