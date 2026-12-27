"""Score records with a trained model: the Transformers export, or a GGUF behind llama-server.

Writes the ID and p for noul, or the ordered probabilities for choice and score.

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
from torenia.serve import PROFILES, require_server

Record = dict[str, Any]
"""One line of `torenia.records` output: `id`, `input`, `target` and `metadata`."""


def ask(server: str, record: Record, *, max_tokens: int | None = None) -> float | list[float]:
    """Send one record to llama-server's `/v1/systemone` and read probabilities in input order."""
    inp = record["input"]
    kind = inp["type"]
    labels = [o["label"] for o in inp["options"]]
    criteria: dict[str, str] | list[str]
    if kind == "score":
        if labels != [str(i) for i in range(len(labels))] or any(o["value"] != i for i, o in enumerate(inp["options"])):
            raise ValueError("server score levels must be numbered from zero")
        criteria = [o["description"] for o in inp["options"]]
    else:
        if (
            kind not in ("noul", "choice")
            or len(set(labels)) != len(labels)
            or (kind == "noul" and labels != ["false", "true"])
        ):
            raise ValueError("invalid decision type or labels")
        criteria = {o["label"]: o["description"] for o in inp["options"]}
    question = dict(type=kind, instructions=inp["instructions"], criteria=criteria)
    body = dict(state=inp["state"], questions={"q": question})

    request = Request(
        server + "/v1/systemone",
        data=json.dumps(body, ensure_ascii=False).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=600) as response:
        payload = json.load(response)
    if max_tokens is not None:
        count = payload.get("usage", {}).get("input_tokens")
        if type(count) is not int or not 0 < count <= max_tokens:
            raise ValueError(f"missing or invalid input length (limit {max_tokens} tokens)")
    answer = payload["answers"]["q"]

    if kind == "noul":
        value = answer["noul"]
        if max_tokens is not None and type(value) not in (int, float):
            raise ValueError("expected a numeric noul score")
        return float(value)
    probabilities = answer["probabilities"]
    if max_tokens is not None and (
        not isinstance(probabilities, dict)
        or set(probabilities) != set(labels)
        or any(type(p) not in (int, float) for p in probabilities.values())
    ):
        raise ValueError("unexpected choice or score response")
    return [float(probabilities[label]) for label in labels]


def export_predictor(export: Path, device: str, *, dtype: Any = None) -> Callable[[Record], float | list[float]]:
    """Load an export with Transformers (torenia.decision)."""
    from torenia.decision import DecisionModel

    model = DecisionModel(export, device=device, dtype=dtype)

    def predict(record: Record) -> float | list[float]:
        probs: list[float] = model.predict(record["input"])["probabilities"]
        return probs[1] if record["input"]["type"] == "noul" else probs

    return predict


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--records", type=Path, required=True, help="torenia.records output")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--export", type=Path, help="export directory, loaded with Transformers")
    source.add_argument("--server", help="llama-server base URL")
    parser.add_argument("--expect-role", choices=PROFILES, help="check the torenia serve alias before scoring")
    parser.add_argument("--device", default="cuda", help="where --export is loaded")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    refuse_existing(args.output)
    if args.expect_role:
        require_server(parser, args.server, args.expect_role)

    records: list[Record] = [json.loads(line) for line in jsonl_lines(args.records.read_text(encoding="utf-8"))]

    predict: Callable[[Record], float | list[float]]
    if args.export:
        predict = export_predictor(args.export, args.device)
    else:
        server: str = args.server.rstrip("/")

        def predict(record: Record) -> float | list[float]:
            return ask(server, record)

    # Written aside and renamed at the end: a run that fails part way leaves no output to refuse the next one.
    part = args.output.with_name(args.output.name + ".part")
    with part.open("w", encoding="utf-8") as f:
        for record in records:
            result = predict(record)
            field = "probabilities" if isinstance(result, list) else "p"
            f.write(json.dumps({"id": record["id"], field: result}, allow_nan=False) + "\n")
    refuse_existing(args.output)
    part.rename(args.output)

    print(args.output, len(records))


if __name__ == "__main__":
    main()
