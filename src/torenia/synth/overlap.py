"""Count what the splits share: groups, questions, evidence texts, titles and entity names.

Splits are separated by the seed of their settings, so a contrast group never crosses a split. Names
are built from the same parts in every split, so entity names, and now and then a whole question, do
repeat; the facts behind them are drawn again. A shared group or a shared evidence text would be a leak:
the script exits with 1 when it finds one. The other counts are printed for the record.

    uv run torenia check overlap --split train train.jsonl --split dev dev.jsonl
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path
from typing import Any

from torenia.jsonl import lines as jsonl_lines

Row = dict[str, Any]

FIELDS = ("groups", "questions", "texts", "titles", "entities", "entity_attributes")


def summary(rows: list[Row]) -> dict[str, set[Any]]:
    """What one split contains, as sets."""
    requirements = [q for r in rows for q in r.get("requirements", [])]

    return dict(
        groups={r["group"] for r in rows},
        questions={r["question"] for r in rows},
        texts={e["text"] for r in rows for e in r["evidence"]},
        titles={e["title"] for r in rows for e in r["evidence"]},
        entities={q["entity"] for q in requirements},
        entity_attributes={(q["entity"], q["attribute"]) for q in requirements},
    )


def compare(splits: dict[str, list[Row]]) -> dict[str, Any]:
    """Sizes per split and shared counts per pair of splits. `leaks` counts shared groups and evidence texts."""
    sets = {name: summary(rows) for name, rows in splits.items()}

    sizes = {name: dict(rows=len(splits[name]), **{f: len(s[f]) for f in FIELDS}) for name, s in sets.items()}
    shared = {f"{a}/{b}": {f: len(sets[a][f] & sets[b][f]) for f in FIELDS} for a, b in itertools.combinations(sets, 2)}
    leaks = sum(v["groups"] + v["texts"] for v in shared.values())

    return dict(sizes=sizes, shared=shared, leaks=leaks)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--split",
        nargs="+",
        action="append",
        required=True,
        metavar=("NAME", "FILE"),
        help="a split name followed by its row files (torenia.synth.accept output)",
    )
    args = parser.parse_args()

    names = [s[0] for s in args.split]
    if len(args.split) < 2 or any(len(s) < 2 for s in args.split) or len(set(names)) != len(names):
        parser.error("give at least two --split NAME FILE... with different names")

    splits: dict[str, list[Row]] = {}
    for name, *paths in args.split:
        splits[name] = [
            json.loads(line) for path in paths for line in jsonl_lines(Path(path).read_text(encoding="utf-8"))
        ]

    report = compare(splits)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    sys.exit(1 if report["leaks"] else 0)


if __name__ == "__main__":
    main()
