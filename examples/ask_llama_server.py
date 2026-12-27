#!/usr/bin/env python3
"""Ask a running llama-server once whether the evidence collected so far answers the question.

The request is the one `docs/guides/serve.md` shows: the question and the evidence in the order they were
shown, the instruction, and the two criteria of the yes/no (`noul`) decision. The answer is the probability
that the evidence already answers every requirement of the question. Start the server first (see the guide):

    llama-server -m ./stop-010/torenia-4b-Q8_0.gguf -c 8192 --parallel 1 --flash-attn on --no-context-shift --port 8099
    uv run python examples/ask_llama_server.py --threshold T
    uv run python examples/ask_llama_server.py --state state.json --threshold T

`--state` is a JSON file holding `question` and `evidence` (a list of `source`, `title` and `text`); without
it a small made-up state is asked. `--threshold` is the stop threshold of the model card, or one you chose
with `torenia calibrate`; without it the probability alone is printed. Needs only the standard library and
this package.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
from urllib.error import URLError

from torenia.evaluation.predict import ask
from torenia.records import CRITERIA, INSTRUCTIONS
from torenia.serve import require_server

EXAMPLE = {
    "question": "青谷市立図書館の開館年は？",
    "evidence": [
        {"source": "aoya-city.example", "title": "市立図書館の沿革", "text": "青谷市立図書館は1987年に開館した。"},
    ],
}


def numbered(state: dict[str, Any]) -> dict[str, Any]:
    """The state as the model reads it: each snippet carries its position, from 1."""
    evidence = [
        dict(number=i, **{k: e[k] for k in ("source", "title", "text")}) for i, e in enumerate(state["evidence"], 1)
    ]
    return {"question": state["question"], "evidence": evidence}


def decision_record(state: dict[str, Any]) -> dict[str, Any]:
    """One stop-or-search question about the state, with torenia's reference instruction and criteria."""
    options = [dict(label=label, description=text) for label, text in CRITERIA.items()]
    return {
        "id": "example",
        "input": dict(state=numbered(state), instructions=INSTRUCTIONS, type="noul", options=options),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--server", default="http://127.0.0.1:8099")
    parser.add_argument("--state", type=Path, help="JSON file with `question` and `evidence`")
    parser.add_argument("--threshold", type=float, help="stop when the probability reaches this")
    parser.add_argument("--check-server", action="store_true", help="require the stop alias from torenia serve")
    args = parser.parse_args()
    if args.check_server:
        require_server(parser, args.server, "stop")

    state = json.loads(args.state.read_text(encoding="utf-8")) if args.state else EXAMPLE
    if any(not {"source", "title", "text"} <= set(e) for e in state.get("evidence", [])) or "question" not in state:
        parser.error("the state needs `question`, and `source`, `title` and `text` in every snippet of `evidence`")
    try:
        probability = ask(args.server.rstrip("/"), decision_record(state))
    except URLError as e:
        parser.exit(1, f"no answer from llama-server at {args.server} ({e.reason}); see docs/guides/serve.md\n")

    print(f"question: {state['question']}")
    print(f"snippets: {len(state['evidence'])}")
    print(f"probability that the evidence answers it: {probability:.3f}")
    if args.threshold is not None:
        print("decision:", "stop and answer" if probability >= args.threshold else "keep searching")


if __name__ == "__main__":
    main()
