"""Fit the temperature and choose the stop threshold on human-labelled states.

Input: records of labelled states from real searches, in the format of `torenia records` (such states are
labelled outside this repository), and the probabilities that the distributed, quantized GGUF returned for
them with temperature 1 (`torenia predict --server`).

1. Temperature: the single T that minimizes the negative log-likelihood of the human labels, applied to
   the logit, searched between 0.05 and 20 (`temperature_at_bound` is true when it stops at an end).
   `torenia export gguf` writes temperature 1; to apply T, divide the logit by it on the caller's side or
   write it into the GGUF's `qwen35.decision.temperature.noul` yourself.
2. Threshold, on the calibrated probability, by two rules. An ambiguous state counts as not sufficient.

   - `chosen`: the lowest threshold with at most `--max-false-stops` stops on states a person did not
     judge sufficient. With few such states among the calibration states, this rule rests on very few
     examples.
   - `chosen_by_share`: the threshold at which `--stop-share` of the sufficient states stop (0.6 unless
     given). It does not depend on how many false stops the calibration states happen to hold. It is also
     given at temperature 1 (`threshold_at_temperature_1`), for a GGUF that keeps the temperature of the
     export; both thresholds stop the same states.

   The table also gives the missed stops at each threshold: sufficient states that would not stop.

3. Size of the acceptance test: how many stops, and so how many questions, a claim about the false-stop
   rate needs, given the share of states a person judged sufficient. This uses the labels only.

4. By search source (when the records carry `metadata.search`): the metrics of each source at the pooled
   temperature, and a leave-one-source-out check. The temperature is fitted on the other sources and
   applied to the left-out one. That is the situation of a search the model has never been calibrated
   on, such as a company's own search.

The states of one question are not independent. Counts are reported per state and per question, and the
upper bound on the false-stop rate uses the stops as given: read it as optimistic when a question
contributes several states.

    uv run torenia calibrate --records real.records.jsonl --predictions real.pred.jsonl
"""

from __future__ import annotations

from .cli import main
from .fit import (
    T_MAX,
    T_MIN,
    AsymmetricTemperature,
    Pair,
    State,
    at_bound,
    fit,
    fit_asymmetric,
    items_at,
    logit,
    nll,
    pairs_of,
    probability,
    read_states,
)
from .report import by_search_source, calibrated, left_out
from .tables import STOP_SHARE, acceptance_size, share_threshold, stops_needed, threshold_table

__all__ = [
    "AsymmetricTemperature",
    "Pair",
    "STOP_SHARE",
    "State",
    "at_bound",
    "T_MAX",
    "T_MIN",
    "acceptance_size",
    "by_search_source",
    "calibrated",
    "fit",
    "fit_asymmetric",
    "items_at",
    "left_out",
    "logit",
    "main",
    "nll",
    "pairs_of",
    "probability",
    "read_states",
    "share_threshold",
    "stops_needed",
    "threshold_table",
]
