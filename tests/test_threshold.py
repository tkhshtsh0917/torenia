"""The share rule of the stop threshold: the point at which a set share of the sufficient states stop."""

from __future__ import annotations

import math
import random

import pytest

from torenia.evaluation import calibrate


def items(sufficient: list[float], other: list[float]) -> list[tuple[float, bool, str]]:
    made = [(p, True, f"s{i}") for i, p in enumerate(sufficient)]

    return made + [(p, False, f"o{i}") for i, p in enumerate(other)]


def test_share_rule_takes_the_sufficient_state_at_that_rank() -> None:
    states = items([0.5, 0.9, 0.7, 0.8, 0.6], [0.95, 0.75, 0.1])

    assert calibrate.share_threshold(states, 0.6) == 0.7
    assert calibrate.share_threshold(states, 0.61) == 0.6
    assert calibrate.share_threshold(states, 1.0) == 0.5
    assert calibrate.share_threshold(states, 0.01) == 0.9


def test_asymmetric_temperature_preserves_positive_tail_and_mapped_stops() -> None:
    pairs = [(-5.0, False), (-5.0, True), (1.0, True), (2.0, True), (4.0, True)] * 5
    scale = calibrate.fit_asymmetric(pairs)
    t = calibrate.fit(pairs)
    assert scale.below_half > scale.at_or_above_half == t
    assert calibrate.nll([(scale.transform(z), y) for z, y in pairs], 1) < calibrate.nll(pairs, t)
    for z in (-6.0, -2.0, -1.0, 0.0, 1.0, 3.0):
        assert (scale.transform(z) >= scale.transform(-2.0)) == (z >= -2.0)
        if z >= 0:
            assert scale.transform(z) == z / t
        else:
            assert z / t < scale.transform(z) < 0


def test_asymmetric_temperature_fallback() -> None:
    for pairs in [[(1.0, True), (2.0, False)], [(-1.0, False), (2.0, True)]]:
        scale = calibrate.fit_asymmetric(pairs)
        assert scale.below_half == scale.at_or_above_half
    for bad in [[], [(1.0, True)], [(math.inf, True), (-1.0, False)]]:
        with pytest.raises(ValueError):
            calibrate.fit_asymmetric(bad)


def test_share_rule_refuses_a_share_outside_its_range_and_states_without_a_sufficient_one() -> None:
    for share in (0.0, -0.1, 1.01):
        with pytest.raises(ValueError):
            calibrate.share_threshold(items([0.5], [0.4]), share)

    with pytest.raises(ValueError):
        calibrate.share_threshold(items([], [0.4]), 0.6)


def labelled_states(seed: int, count: int = 120) -> list[calibrate.State]:
    rng = random.Random(seed)
    states = []

    for n in range(count):
        sufficient = rng.random() < 0.35
        logit = rng.gauss(2.0 if sufficient else -1.0, 2.5)
        states.append(
            calibrate.State(logit, sufficient, f"q{n // 3}", "sufficient" if sufficient else "missing", "web")
        )

    return states


@pytest.mark.parametrize("seed", range(5))
def test_report_gives_the_share_threshold_at_the_fitted_temperature_and_at_temperature_1(seed: int) -> None:
    states = labelled_states(seed)
    report = calibrate.calibrated(states, 0, 0.05)
    chosen, t = report["chosen_by_share"], calibrate.fit(calibrate.pairs_of(states))

    ranked = sorted((s.logit for s in states if s.sufficient), reverse=True)
    logit = ranked[math.ceil(0.6 * len(ranked)) - 1]
    stopped = [s for s in states if s.logit >= logit]

    assert report["stop_share"] == 0.6
    assert chosen["threshold_at_temperature_1"] == calibrate.probability(logit, 1.0)
    assert chosen["threshold"] == calibrate.probability(logit, t)
    assert chosen["stops"] == len(stopped)
    assert chosen["false_stops"] == sum(not s.sufficient for s in stopped)
    assert chosen["missed_stops"] == len(ranked) - sum(s.sufficient for s in stopped)


def test_report_follows_the_share_it_is_given() -> None:
    states = labelled_states(11)
    low, high = (calibrate.calibrated(states, 0, 0.05, share)["chosen_by_share"] for share in (0.3, 0.9))

    assert low["threshold"] > high["threshold"] and low["stops"] < high["stops"]


@pytest.mark.parametrize("seed", range(20))
def test_the_threshold_at_temperature_1_stops_the_same_states_on_the_given_probabilities(seed: int) -> None:
    rng = random.Random(f"raw|{seed}")
    states = []
    for n in range(300):
        p = rng.random()
        sufficient = rng.random() < p
        states.append(calibrate.State(calibrate.logit(p), sufficient, f"q{n}", "x", "web", p))

    chosen = calibrate.calibrated(states, 0, 0.05)["chosen_by_share"]
    assert sum(s.p is not None and s.p >= chosen["threshold_at_temperature_1"] for s in states) == chosen["stops"]


def test_a_temperature_pushed_to_the_end_of_the_range_is_flagged() -> None:
    separable = [calibrate.State(z, z > 0, f"q{z}", "x", "web") for z in (-3.0, -2.0, -1.0, 1.0, 2.0, 3.0)]
    assert calibrate.calibrated(separable, 0, 0.05)["temperature_at_bound"] is True
    assert calibrate.calibrated(labelled_states(1), 0, 0.05)["temperature_at_bound"] is False
