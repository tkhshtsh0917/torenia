#!/usr/bin/env python3
"""Put the stop decision into a search loop: search, add what was found, ask the model, stop or go on.

Each round takes the next result the search returns, adds it to the evidence, and asks the model the
probability that the evidence already answers the question. The loop stops at the first round whose
probability reaches the threshold, or after `--rounds` rounds, and the agent then answers from the
evidence it has. The model is asked through llama-server (`--server`) or a Transformers export
(`--export`, needs the `model` dependency group).

The search here is a stand-in: a few made-up pages in a fixed rank, the first of which does not answer the
question. Replace `search` with your own retrieval; the loop and the decision stay the same.

    uv run python examples/search_loop.py --threshold T
    uv run python examples/search_loop.py --export RUN/export --device cpu --threshold T

`--threshold` is the stop threshold of the model card, or one you chose on your own search with
`torenia calibrate`.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from urllib.error import URLError

from ask_llama_server import decision_record

from torenia.evaluation.predict import ask, export_predictor
from torenia.serve import require_server

Page = dict[str, str]

PAGES: list[Page] = [
    {
        "source": "aoya-news.example",
        "title": "青谷市の図書館、改修へ",
        "text": "青谷市立図書館は来年度に改修工事を行う。",
    },
    {"source": "aoya-city.example", "title": "市立図書館の沿革", "text": "青谷市立図書館は1987年に開館した。"},
    {"source": "travel.example", "title": "青谷の観光案内", "text": "青谷市には美術館と図書館がある。"},
]


def search(question: str) -> Iterator[Page]:
    """The stand-in search: the made-up pages in their rank, whatever the question."""
    yield from PAGES


def loop(question: str, decide: Callable[[dict[str, Any]], float], threshold: float, rounds: int) -> list[Page]:
    """Search until the model says the evidence answers the question; return the evidence to answer from."""
    evidence: list[Page] = []

    for number, page in enumerate(search(question), 1):
        evidence.append(page)
        probability = decide(decision_record({"question": question, "evidence": evidence}))
        stop = probability >= threshold
        print(f"round {number}: + {page['title']}  probability {probability:.3f}  {'stop' if stop else 'go on'}")

        if stop or number == rounds:
            break

    return evidence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--question", default="青谷市立図書館の開館年は？")
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--rounds", type=int, default=3, help="the most searches before answering anyway")
    model = parser.add_mutually_exclusive_group()
    model.add_argument("--server", default="http://127.0.0.1:8099", help="llama-server base URL")
    model.add_argument("--export", type=Path, help="Transformers export directory")
    parser.add_argument("--device", default="cuda", help="where --export is loaded")
    parser.add_argument("--check-server", action="store_true", help="require the stop alias from torenia serve")
    args = parser.parse_args()
    if args.check_server:
        require_server(parser, None if args.export else args.server, "stop")

    predict = export_predictor(args.export, args.device) if args.export else None

    def decide(record: dict[str, Any]) -> float:
        p = predict(record) if predict else ask(args.server.rstrip("/"), record)
        if isinstance(p, list):
            raise ValueError("this loop needs a noul decision")
        return p

    try:
        evidence = loop(args.question, decide, args.threshold, args.rounds)
    except URLError as e:
        parser.exit(1, f"no answer from llama-server at {args.server} ({e.reason}); see docs/guides/serve.md\n")
    print(f"answer from {len(evidence)} snippet(s):", " / ".join(page["text"] for page in evidence))


if __name__ == "__main__":
    main()
