"""Compare training runs on the yardstick fixed before they were run.

For every run directory and every set of weights it scored (`last`, `average50`, ...):

- false stops, missed stops and group accuracy on the development records (torenia.evaluation.score);
- the margin inside each group: the lowest logit gap z of its sufficient states minus the highest z of
  its other states. Counts of wrong decisions barely move once a model is good; the margin still does.
- with `--order`: how many reordered records are decided differently from the record they came from,
  and how far z moves;
- with `--extra`: false stops and missed stops on further record files (for example a held-out domain).

Runs named `<recipe>-s<seed>` are also summarized per recipe: the mean and the worst seed.

    uv run torenia screen --records dev.main.jsonl --order dev.order.jsonl \\
        --extra heldout.main.jsonl --runs runs/base-s42 runs/base-s7 runs/group-s42 runs/group-s7 --output screen.json
"""

from __future__ import annotations

from .cli import main
from .measures import Json, Record, gap, is_sufficient, margins, order_stability, read_jsonl
from .runs import by_recipe, evaluate, scored

__all__ = [
    "Json",
    "Record",
    "by_recipe",
    "evaluate",
    "gap",
    "is_sufficient",
    "main",
    "margins",
    "order_stability",
    "read_jsonl",
    "scored",
]
