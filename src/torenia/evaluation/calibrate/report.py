"""The calibration report: the fit, the metrics before and after it, and the check by search source."""

from __future__ import annotations

from typing import Any

from torenia.evaluation.score import summarize

from .fit import Pair, State, at_bound, fit, items_at, nll, pairs_of
from .tables import STOP_SHARE, acceptance_size, share_threshold, threshold_table


def left_out(inside: list[State], outside: list[Pair]) -> dict[str, Any]:
    """A temperature fitted without one search source, applied to it."""
    t_out = fit(outside)
    inside_pairs = pairs_of(inside)
    has_both_labels = len({s.sufficient for s in inside}) == 2

    return dict(
        temperature=round(t_out, 4),
        nll=round(nll(inside_pairs, t_out), 4),
        nll_at_own_fit=round(nll(inside_pairs, fit(inside_pairs)), 4) if has_both_labels else None,
        metrics=summarize(items_at(inside, t_out), 0.5),
    )


def by_search_source(states: list[State], pooled_temperature: float) -> dict[str, dict[str, Any]]:
    """Per search source: the metrics at the pooled temperature, and the leave-one-source-out check."""
    sources = sorted({s.search for s in states})
    report = {}
    for search in sources:
        inside = [s for s in states if s.search == search]
        outside = pairs_of([s for s in states if s.search != search])
        entry: dict[str, Any] = dict(
            states=len(inside),
            sufficient=sum(s.sufficient for s in inside),
            at_pooled_temperature=summarize(items_at(inside, pooled_temperature), 0.5),
        )
        if len({y for _, y in outside}) == 2 and len(sources) > 1:
            entry["left_out"] = left_out(inside, outside)
        report[search] = entry

    return report


def by_share(states: list[State], temperature: float, table: list[dict[str, Any]], share: float) -> dict[str, Any]:
    """The table row of the share rule's threshold, with the same threshold at temperature 1.

    Dividing the logit by a temperature keeps the order of the states, so both thresholds stop the same states.
    """
    threshold = share_threshold(items_at(states, temperature), share)
    row = next(row for row in table if row["threshold"] == threshold)

    return dict(row, threshold_at_temperature_1=share_threshold(items_at(states, 1.0), share))


def calibrated(
    states: list[State], max_false_stops: int, false_stop_limit: float, stop_share: float = STOP_SHARE
) -> dict[str, Any]:
    """The fitted temperature, the metrics before and after it, and the threshold by each of the two rules.

    Raises:
        ValueError: if the labels are all the same, or the stop share is not above 0 and at most 1.
    """
    pairs = pairs_of(states)
    if len({y for _, y in pairs}) < 2:
        raise ValueError("the labels are all the same; a temperature cannot be fitted")

    t = fit(pairs)
    table = threshold_table(items_at(states, t))
    allowed = [row for row in table if row["false_stops"] <= max_false_stops]
    share = sum(y for _, y in pairs) / len(pairs)

    return dict(
        states=len(states),
        questions=len({s.group for s in states}),
        labels={k: sum(s.label == k for s in states) for k in sorted({s.label for s in states})},
        sufficient_share=round(share, 4),
        acceptance_size=acceptance_size(share, false_stop_limit),
        temperature=round(t, 4),
        temperature_at_bound=at_bound(t),
        nll_before=round(nll(pairs, 1.0), 4),
        nll_after=round(nll(pairs, t), 4),
        before=summarize(items_at(states, 1.0), 0.5),
        after=summarize(items_at(states, t), 0.5),
        by_search=by_search_source(states, t),
        max_false_stops=max_false_stops,
        chosen=min(allowed, key=lambda row: row["threshold"]) if allowed else None,
        stop_share=stop_share,
        chosen_by_share=by_share(states, t, table, stop_share),
        thresholds=table,
    )
