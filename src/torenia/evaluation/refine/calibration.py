"""Fit a monotone affine correction to the log odds of pooled probabilities."""

from __future__ import annotations

import math
from dataclasses import replace

from ..research.verified import calibrate
from .policy import Gate, log_odds


def fit_gate(gate: Gate, examples: list[tuple[list[float], bool]]) -> Gate:
    """Fit on labeled development questions only. Keep temperature, prompt and decision cutoff fixed.

    For each nonnegative slope, solve the intercept score equation and then use the
    sign of the profile derivative to bisect the slope. The bounded fit remains
    finite even for perfectly separable observations.
    """
    if any(type(y) is not bool for _, y in examples) or len({y for _, y in examples}) != 2:
        raise ValueError("need both boolean labels")
    if not gate.bidirectional and any(len(row) != 1 for row, _ in examples):
        raise ValueError("single-direction gate expects one score per state")
    base = replace(gate, slope=1.0, bias=0.0)
    data = [(log_odds(base.probability(raw)), y) for raw, y in examples]
    if len({z for z, _ in data}) < 2:
        raise ValueError("cannot identify a slope with constant scores")

    def solve(a: float) -> tuple[float, float]:
        lo, hi = -10.0, 10.0
        for _ in range(40):
            b = (lo + hi) / 2
            if math.fsum(calibrate(a * z + b, 1, 1) - y for z, y in data) > 0:
                hi = b
            else:
                lo = b
        b = (lo + hi) / 2
        return b, math.fsum(z * (calibrate(a * z + b, 1, 1) - y) for z, y in data)

    lo, hi = 0.0, 10.0
    for _ in range(40):
        a = (lo + hi) / 2
        _, grad = solve(a)
        if grad > 0:
            hi = a
        else:
            lo = a
    a = (lo + hi) / 2
    b, _ = solve(a)
    return replace(gate, slope=a, bias=b)
