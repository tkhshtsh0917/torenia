"""Compare two models on the same labelled states by how well they rank them (AUC).

Use it to ask whether one model, such as the trained one, is clearly better than another, such as the
untrained base, on labelled states from real searches. A threshold would have to be chosen for each model, so the comparison uses the area under the
ROC curve, which needs none: the probability that a sufficient state gets a higher score than a state
that is not sufficient, with ties counted as half.

The difference is tested with a paired bootstrap over questions (the states of one question are drawn
together). "Clearly better" means that the one-sided 95% lower bound of the difference is above zero.

    uv run torenia compare --records real.records.jsonl \\
        --predictions real.model.pred.jsonl --baseline real.base.pred.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from torenia.jsonl import lines as jsonl_lines

Scored = tuple[float, float, bool, str]
"""One state: the model's score, the baseline's score, whether it is sufficient, and its question."""


def auc(pairs: list[tuple[float, bool]]) -> float | None:
    """Area under the ROC curve from (score, label) pairs; None when one of the two labels is absent."""
    ordered = sorted(pairs, key=lambda x: x[0])
    positives = sum(y for _, y in ordered)
    negatives = len(ordered) - positives
    if positives == 0 or negatives == 0:
        return None

    # Sum of the ranks of the positives, with tied scores sharing their mean rank.
    rank_sum = 0.0
    i = 0
    while i < len(ordered):
        j = i
        while j < len(ordered) and ordered[j][0] == ordered[i][0]:
            j += 1
        mean_rank = (i + 1 + j) / 2
        rank_sum += mean_rank * sum(y for _, y in ordered[i:j])
        i = j

    return (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def read_scored(records: Path, predictions: Path, baseline: Path) -> list[Scored]:
    """Join the records with both prediction files.

    Raises:
        KeyError: if a record has no prediction in one of the files.
    """

    def scores(path: Path) -> dict[str, float]:
        return {r["id"]: r["p"] for r in map(json.loads, jsonl_lines(path.read_text(encoding="utf-8")))}

    ours, theirs = scores(predictions), scores(baseline)

    out: list[Scored] = []
    for line in jsonl_lines(records.read_text(encoding="utf-8")):
        r = json.loads(line)
        out.append((ours[r["id"]], theirs[r["id"]], r["target"]["probabilities"][1] >= 0.5, r["group_id"]))

    return out


def bootstrap(groups: dict[str, list[Scored]], resamples: int, seed: str) -> tuple[list[float], int]:
    """The AUC differences of `resamples` resamples by question, sorted, and how many draws had one label only."""
    names = sorted(groups)
    rng = random.Random(seed)
    differences: list[float] = []
    redrawn = 0
    while len(differences) < resamples:
        sample = [s for name in rng.choices(names, k=len(names)) for s in groups[name]]
        a = auc([(x, y) for x, _, y, _ in sample])
        b = auc([(x, y) for _, x, y, _ in sample])
        if a is None or b is None:
            redrawn += 1  # a resample with one label only has no AUC
            continue
        differences.append(a - b)

    return sorted(differences), redrawn


def compare(states: list[Scored], resamples: int, seed: str) -> dict[str, Any]:
    """Both AUCs, their difference, and the bootstrap bound of the difference.

    Raises:
        ValueError: if the states hold only one of the two labels, or `resamples` is not positive.
    """
    if resamples < 1:
        raise ValueError("resamples must be at least 1")

    model = auc([(a, y) for a, _, y, _ in states])
    base = auc([(b, y) for _, b, y, _ in states])
    if model is None or base is None:
        raise ValueError("the labels are all the same; AUC is undefined")

    groups: dict[str, list[Scored]] = {}
    for s in states:
        groups.setdefault(s[3], []).append(s)
    differences, redrawn = bootstrap(groups, resamples, seed)
    lower = differences[int(0.05 * resamples)]

    return dict(
        states=len(states),
        questions=len(groups),
        sufficient=sum(y for _, _, y, _ in states),
        auc_model=round(model, 4),
        auc_baseline=round(base, 4),
        difference=round(model - base, 4),
        difference_lower95=round(lower, 4),
        clearly_better=lower > 0,
        resamples=resamples,
        resamples_redrawn=redrawn,
        seed=seed,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True, help="the model's probabilities")
    parser.add_argument("--baseline", type=Path, required=True, help="the baseline's probabilities")
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--seed", default="compare")
    args = parser.parse_args()

    report = compare(read_scored(args.records, args.predictions, args.baseline), args.resamples, args.seed)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
