"""The false stops at each threshold, and how large an acceptance test has to be."""

from __future__ import annotations

import math
from typing import Any

from torenia.evaluation.score import Item, upper

STOP_SHARE = 0.6
"""The share of the sufficient calibration states that stop at the threshold of the share rule."""


def threshold_table(after: list[Item]) -> list[dict[str, Any]]:
    """For every observed probability used as the threshold: the stops, the false stops and the missed stops."""
    should_stop = sum(y for _, y, _ in after)

    table = []
    for threshold in sorted({p for p, _, _ in after}):
        stops = [(p, y, g) for p, y, g in after if p >= threshold]
        false = sum(not y for _, y, _ in stops)
        bound = upper(false, len(stops))
        assert bound is not None  # the state that sets the threshold is itself a stop

        table.append(
            dict(
                threshold=threshold,
                stops=len(stops),
                questions_stopped=len({g for _, _, g in stops}),
                false_stops=false,
                false_stop_rate_upper95=round(bound, 4),
                missed_stops=should_stop - (len(stops) - false),
            )
        )

    return table


def share_threshold(items: list[Item], share: float) -> float:
    """The probability at which `share` of the sufficient states stop; a state stops at or above it.

    Raises:
        ValueError: if `share` is not above 0 and at most 1, or no state is sufficient.
    """
    if not 0 < share <= 1:
        raise ValueError("the stop share must be above 0 and at most 1")

    ranked = sorted((p for p, y, _ in items if y), reverse=True)
    if not ranked:
        raise ValueError("no state is sufficient; the share rule has nothing to rank")

    return ranked[math.ceil(share * len(ranked)) - 1]


def stops_needed(false_stops: int, limit: float) -> int:
    """The fewest stops at which `false_stops` false stops keep the one-sided 95% upper bound at or under `limit`.

    Raises:
        ValueError: if `limit` is not between 0 and 1; no number of stops would reach it.
    """
    if not 0 < limit < 1:
        raise ValueError("the false-stop limit must be between 0 and 1")

    n = false_stops + 1
    while True:
        bound = upper(false_stops, n)
        if bound is not None and bound <= limit:
            return n
        n += 1


def acceptance_size(sufficient_share: float, limit: float) -> list[dict[str, Any]]:
    """Stops and questions an acceptance test needs for a false-stop bound of `limit`, by tolerated false stops.

    The number of questions assumes one state per question and a model that stops on every sufficient state
    and on no other, so it is a lower limit: a model that misses stops needs more questions.
    """
    rows = []
    for tolerated in range(4):
        needed = stops_needed(tolerated, limit)
        rows.append(
            dict(
                false_stops_tolerated=tolerated,
                stops_needed=needed,
                questions_needed=math.ceil(needed / sufficient_share) if sufficient_share > 0 else None,
            )
        )

    return rows
