"""Score records with a trained model: the Transformers export, or a GGUF behind llama-server.

Writes one line per record: its ID and the probability of `true`. `torenia.evaluation.score` turns these into metrics.

    uv run torenia predict --records dev.records.jsonl --export RUN/export --output dev.pred.jsonl
    uv run torenia predict --records dev.records.jsonl --server http://127.0.0.1:8099 \\
        --output dev.pred.jsonl

`--export` needs torch, transformers and tokenizers (torenia.decision); `--server` needs nothing installed.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

from torenia.jsonl import lines as jsonl_lines
from torenia.outputs import refuse_existing

Record = dict[str, Any]
"""One line of `torenia.records` output: `id`, `input`, `target` and `metadata`."""


def ask(server: str, record: Record) -> float:
    """Send one record to llama-server's `/v1/systemone` and return the probability of `true`."""
    inp = record["input"]
    question = dict(
        type="noul",
        instructions=inp["instructions"],
        criteria={o["label"]: o["description"] for o in inp["options"]},
    )
    body = dict(state=inp["state"], questions={"q": question})

    request = Request(
        server + "/v1/systemone",
        data=json.dumps(body, ensure_ascii=False).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=600) as response:
        answer: float = json.load(response)["answers"]["q"]["noul"]

    return answer


def export_predictor(export: Path, device: str) -> Callable[[Record], float]:
    """Load an export with Transformers (torenia.decision)."""
    from torenia.decision import DecisionModel

    model = DecisionModel(export, device=device)

    def predict(record: Record) -> float:
        probability: float = model.predict(record["input"])["probabilities"][1]
        return probability

    return predict


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--records", type=Path, required=True, help="torenia.records output")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--export", type=Path, help="export directory, loaded with Transformers")
    source.add_argument("--server", help="llama-server base URL")
    parser.add_argument("--device", default="cuda", help="where --export is loaded")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    refuse_existing(args.output)

    records: list[Record] = [json.loads(line) for line in jsonl_lines(args.records.read_text(encoding="utf-8"))]

    predict: Callable[[Record], float]
    if args.export:
        predict = export_predictor(args.export, args.device)
    else:
        server: str = args.server.rstrip("/")

        def predict(record: Record) -> float:
            return ask(server, record)

    # Written aside and renamed at the end: a run that fails part way leaves no output to refuse the next one.
    part = args.output.with_name(args.output.name + ".part")
    with part.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(dict(id=record["id"], p=predict(record))) + "\n")
    refuse_existing(args.output)
    part.rename(args.output)

    print(args.output, len(records))


if __name__ == "__main__":
    main()
