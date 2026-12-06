"""The `torenia check gguf` command."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from torenia.jsonl import lines as jsonl_lines
from torenia.outputs import refuse_existing, write_new
from torenia.records import Row, to_request

from .rows import compare, summarize
from .server import render_native


def main() -> None:
    parser = argparse.ArgumentParser(
        description=sys.modules[__package__].__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--server", required=True)
    parser.add_argument("--rows", type=Path, required=True, help="accepted torenia rows")
    parser.add_argument("--renderer", type=Path, required=True)
    parser.add_argument("--template", type=Path, required=True, help="the GGUF's tokenizer.chat_template.systemone")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--device", default="cuda", help="where --export is loaded (cuda, cpu, mps)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    refuse_existing(args.output)

    from torenia.decision import DecisionModel

    rows: list[Row] = [json.loads(line) for line in jsonl_lines(args.rows.read_text(encoding="utf-8"))]
    rows = rows[: args.limit]
    if not rows:
        parser.error(f"no rows to compare in {args.rows} (--limit {args.limit})")

    model = DecisionModel(args.export, device=args.device)
    requests = [to_request(row) for row in rows]
    native = render_native(args.renderer, args.template, requests)

    results = [
        compare(model, args.server.rstrip("/"), row, request, native_text)
        for row, request, native_text in zip(rows, requests, native, strict=True)
    ]
    summary = summarize(results)

    write_new(args.output, json.dumps(dict(summary=summary, rows=results), ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
