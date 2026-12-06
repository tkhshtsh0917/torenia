"""Metrics for the stop decision, from records and predictions (torenia.evaluation.predict).

The report gives:
- group accuracy: a contrast group counts only when every state in it is decided correctly. Item
  accuracy hides differences that this shows, because most states of a group are easy.
- false stops: stops on states that are not sufficient, with a one-sided 95% exact upper bound on the
  rate among stops.
- the same by form, contrast kind and domain, and NLL, Brier and ECE of the probability.
  ECE here bins the stop probability into 15 equal-width bins and compares it with the share of states
  that should stop. SearchJev's code bins the confidence of the chosen option instead (also 15 bins), so
  the two numbers are not the same quantity.

A record with reversed polarity is turned back first, so every number is about "stop".

    uv run torenia score --records dev.records.jsonl --predictions dev.pred.jsonl --threshold 0.5
"""

from __future__ import annotations

from .cli import main
from .metrics import ECE_BINS, Item, Summary, binomial_cdf, ece_of, summarize, upper, whole_groups
from .slices import slice_names, slices_of

__all__ = [
    "ECE_BINS",
    "Item",
    "Summary",
    "binomial_cdf",
    "ece_of",
    "main",
    "slice_names",
    "slices_of",
    "summarize",
    "upper",
    "whole_groups",
]
