"""The numbers of one slice: group accuracy, false stops with an exact upper bound, NLL, Brier and ECE."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

Item = tuple[float, bool, str]
"""One state: the probability of "stop", whether it should stop, and its contrast group."""

Summary = dict[str, Any]
"""The metrics of one slice, as written to the report."""

ECE_BINS = 15


def binomial_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p), summed in log space so that large n does not overflow."""
    if p <= 0:
        return 1.0
    if p >= 1:
        return 1.0 if k >= n else 0.0

    log_p, log_q = math.log(p), math.log1p(-p)
    log_terms = [
        math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * log_p + (n - i) * log_q
        for i in range(k + 1)
    ]
    largest = max(log_terms)

    return math.exp(largest) * sum(math.exp(t - largest) for t in log_terms)


def upper(k: int, n: int, alpha: float = 0.05) -> float | None:
    """One-sided exact (Clopper-Pearson) upper bound for k events in n trials; None when n is 0."""
    if n == 0:
        return None
    if k >= n:
        return 1.0

    # Bisection on p: the bound is the p at which seeing k or fewer events has probability alpha.
    low, high = k / n, 1.0
    for _ in range(60):
        mid = (low + high) / 2
        if binomial_cdf(k, n, mid) > alpha:
            low = mid
        else:
            high = mid

    return high


def whole_groups(items: list[Item], threshold: float) -> list[bool]:
    """Per group of two or more states: is every state in it decided correctly?"""
    groups: defaultdict[str, list[bool]] = defaultdict(list)
    for p, y, g in items:
        groups[g].append((p >= threshold) == y)

    return [all(v) for v in groups.values() if len(v) > 1]


def ece_of(items: list[Item]) -> float:
    """The expected calibration error of the stop probability, over equal-width bins."""
    bins: defaultdict[int, list[tuple[float, bool]]] = defaultdict(list)
    for p, y, _ in items:
        bins[min(int(p * ECE_BINS), ECE_BINS - 1)].append((p, y))

    n = len(items)
    return sum(len(b) / n * abs(sum(p for p, _ in b) / len(b) - sum(y for _, y in b) / len(b)) for b in bins.values())


def summarize(items: list[Item], threshold: float) -> Summary:
    """Decision and probability metrics for one slice."""
    n = len(items)
    stops = [(p, y) for p, y, _ in items if p >= threshold]
    false_stops = sum(not y for _, y in stops)
    bound = upper(false_stops, len(stops))
    whole = whole_groups(items, threshold)
    eps = 1e-7
    nll = -sum(math.log(min(max(p if y else 1 - p, eps), 1)) for p, y, _ in items) / n

    return dict(
        n=n,
        accuracy=round(sum((p >= threshold) == y for p, y, _ in items) / n, 4),
        group_accuracy=round(sum(whole) / len(whole), 4) if whole else None,
        groups=len(whole),
        should_stop=sum(y for _, y, _ in items),
        stops=len(stops),
        false_stops=false_stops,
        false_stop_rate_upper95=round(bound, 4) if bound is not None else None,
        missed_stops=sum(y and p < threshold for p, y, _ in items),
        nll=round(nll, 4),
        brier=round(sum((p - y) ** 2 for p, y, _ in items) / n, 4),
        ece=round(ece_of(items), 4),
    )
