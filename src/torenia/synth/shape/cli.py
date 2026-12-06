"""The `torenia synth shape` command."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from torenia.jsonl import lines as jsonl_lines
from torenia.outputs import refuse_existing

from .pieces import reshape


def main() -> None:
    parser = argparse.ArgumentParser(
        description=sys.modules[__package__].__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--input", type=Path, required=True, help="rows of torenia.synth.accept (torenia-row-v1)")
    parser.add_argument("--seed", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    refuse_existing(args.output)

    rows = [json.loads(line) for line in jsonl_lines(args.input.read_text(encoding="utf-8"))]
    with args.output.open("x", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(reshape(row, args.seed), ensure_ascii=False) + "\n")

    print(args.output, len(rows), hashlib.sha256(args.output.read_bytes()).hexdigest())
