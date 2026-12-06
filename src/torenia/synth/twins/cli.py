"""The `torenia synth twins` command."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from torenia.jsonl import lines as jsonl_lines
from torenia.outputs import refuse_existing

from .make import twinned


def main() -> None:
    parser = argparse.ArgumentParser(
        description=sys.modules[__package__].__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--input", type=Path, required=True, help="settings of torenia.synth.settings")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    refuse_existing(args.output)

    rows = [json.loads(line) for line in jsonl_lines(args.input.read_text(encoding="utf-8"))]
    made = [s for row in rows for s in twinned(row)]

    with args.output.open("x", encoding="utf-8") as f:
        for setting in made:
            f.write(json.dumps(setting, ensure_ascii=False) + "\n")

    print(
        args.output,
        len(rows),
        "settings,",
        len(made) - len(rows),
        "twins",
        hashlib.sha256(args.output.read_bytes()).hexdigest(),
    )
