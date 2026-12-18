"""The states with their logits, and the temperature that fits them best."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import NamedTuple

from torenia.evaluation.score import Item
from torenia.jsonl import lines as jsonl_lines

Pair = tuple[float, bool]
"""A logit at temperature 1 and the human label (true when judged sufficient)."""


T_MIN, T_MAX = 0.05, 20.0


class State(NamedTuple):
    """One human-labelled state with the model's logit at temperature 1, and the probability it was given.

    At temperature 1 the probability itself is used: rebuilding it from the clipped logit can move it by a
    rounding step, and ties the probabilities beyond the clip.
    """

    logit: float
    sufficient: bool
    group: str
    label: str
    search: str
    p: float | None = None


def logit(p: float, eps: float = 1e-6) -> float:
    """The log-odds of a probability, clipped away from 0 and 1."""
    p = min(max(p, eps), 1 - eps)
    return math.log(p / (1 - p))


def probability(z: float, temperature: float) -> float:
    """The probability of a logit after dividing it by the temperature."""
    return 1 / (1 + math.exp(-z / temperature))


def nll(items: list[Pair], t: float) -> float:
    """Mean negative log-likelihood of the labels at temperature t."""
    total = 0.0
    for z, y in items:
        s = z / t if y else -z / t
        # log(1 + exp(-s)); for very negative s this is -s to machine precision.
        total += math.log1p(math.exp(-s)) if s > -30 else -s

    return total / len(items)


def at_bound(t: float) -> bool:
    """Is the fitted temperature within 1% of an end of the search range? Then the data pushed it there."""
    return t <= T_MIN * 1.01 or t >= T_MAX / 1.01


def fit(items: list[Pair]) -> float:
    """Golden-section search for the temperature on a log scale between T_MIN and T_MAX."""
    low, high = math.log(T_MIN), math.log(T_MAX)
    ratio = (math.sqrt(5) - 1) / 2
    a, b = high - ratio * (high - low), low + ratio * (high - low)

    for _ in range(80):
        if nll(items, math.exp(a)) < nll(items, math.exp(b)):
            high, b = b, a
            a = high - ratio * (high - low)
        else:
            low, a = a, b
            b = low + ratio * (high - low)

    return math.exp((low + high) / 2)


class AsymmetricTemperature(NamedTuple):
    """Additional softening below 0.5, with the pooled temperature on the positive side."""

    below_half: float
    at_or_above_half: float

    def transform(self, z: float) -> float:
        """Map a raw logit or a raw stop threshold to calibrated log odds."""
        return z / (self.below_half if z < 0 else self.at_or_above_half)


def fit_asymmetric(items: list[Pair]) -> AsymmetricTemperature:
    """Keep all positive decisions at the pooled fit and only allow softer negative predictions."""
    if len({y for _, y in items}) < 2 or any(not math.isfinite(z) for z, _ in items):
        raise ValueError("need finite logits and both labels")
    pooled = fit(items)
    negative = [(z, y) for z, y in items if z < 0]
    lower = fit(negative) if len({y for _, y in negative}) == 2 else pooled
    return AsymmetricTemperature(max(pooled, lower), pooled)


def read_states(records: Path, predictions: Path) -> list[State]:
    """Join the records with the predictions.

    Raises:
        ValueError: if a record is a reversed or per-requirement question.
    """
    lines = jsonl_lines(predictions.read_text(encoding="utf-8"))
    p_of: dict[str, float] = {r["id"]: r["p"] for r in map(json.loads, lines)}

    states = []
    for line in jsonl_lines(records.read_text(encoding="utf-8")):
        r = json.loads(line)
        meta = r["metadata"]

        if meta.get("polarity") == "reversed" or meta.get("question", "sufficient") != "sufficient":
            raise ValueError("calibrate on the direct main question only")

        states.append(
            State(
                logit=logit(p_of[r["id"]]),
                sufficient=r["target"]["probabilities"][1] >= 0.5,
                group=r["group_id"],
                label=meta["label"],
                search=meta.get("search", "unknown"),
                p=p_of[r["id"]],
            )
        )

    return states


def items_at(states: list[State], temperature: float) -> list[Item]:
    """The states as scoring items, with the probability at the given temperature (the given one at 1)."""
    return [
        (s.p if temperature == 1.0 and s.p is not None else probability(s.logit, temperature), s.sufficient, s.group)
        for s in states
    ]


def pairs_of(states: list[State]) -> list[Pair]:
    return [(s.logit, s.sufficient) for s in states]
