"""Write the records of accepted rows, with a manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from torenia.jsonl import lines as jsonl_lines
from torenia.outputs import refuse_existing, write_new

from .fixed import to_record
from .shapes import Record, Row
from .variants import load_variants, to_records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=sys.modules[__package__].__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--rows", type=Path, nargs="+", required=True, help="accepted rows (torenia.synth.accept)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--instructions", type=Path, help="instruction variants (torenia.synth.instructions)")
    parser.add_argument("--requirements", choices=("all", "one"), help="add questions about single requirements")
    parser.add_argument("--polarity", choices=("direct", "reversed", "all"), default="direct")
    parser.add_argument("--exclude-kinds", help="regular expression; rows whose contrast kind matches are left out")

    return parser


def manifest(args: argparse.Namespace, rows: list[Row], kept: list[Row], records: list[Record]) -> dict[str, Any]:
    """Where the records came from, and what they hold."""
    meta = [r["metadata"] for r in records]
    instructions_sha256 = hashlib.sha256(args.instructions.read_bytes()).hexdigest() if args.instructions else None

    return dict(
        protocol=meta[0]["protocol"],
        source=[str(p) for p in args.rows],
        source_sha256=[hashlib.sha256(p.read_bytes()).hexdigest() for p in args.rows],
        instructions_sha256=instructions_sha256,
        output_sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
        rows=len(rows),
        excluded=len(rows) - len(kept),
        excluded_kinds=args.exclude_kinds,
        records=len(records),
        questions=dict(Counter(m.get("question", "sufficient") for m in meta)),
        polarity=dict(Counter(m.get("polarity", "direct") for m in meta)),
        true=sum(r["target"]["probabilities"][1] for r in records),
        subsets=dict(Counter(r["subset"] for r in records)),
    )


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.requirements and not args.instructions:
        parser.error("--requirements needs --instructions")
    refuse_existing(args.output, args.output.with_suffix(".manifest.json"))

    rows: list[Row] = [json.loads(line) for path in args.rows for line in jsonl_lines(path.read_text(encoding="utf-8"))]
    kept = [r for r in rows if not (args.exclude_kinds and re.search(args.exclude_kinds, r["kind"]))]
    if not kept:
        parser.error(f"no rows left of {len(rows)} (--exclude-kinds {args.exclude_kinds})")

    if args.instructions:
        variants = load_variants(args.instructions, args.polarity)
        needed = ["sufficient"] + (["requirement"] if args.requirements else [])
        missing = [q for q in needed if not variants.get(q)]
        if missing:
            parser.error(f"{args.instructions} has no {' or '.join(missing)} variant (--polarity {args.polarity})")
        records = [record for row in kept for record in to_records(row, variants, args.requirements)]
    else:
        print("fixed instruction texts: diagnostics only, not training data")
        records = [to_record(row) for row in kept]
    if len({r["id"] for r in records}) != len(records):
        raise ValueError("duplicate ids")

    with args.output.open("x", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    report = manifest(args, rows, kept, records)
    write_new(args.output.with_suffix(".manifest.json"), json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False))
