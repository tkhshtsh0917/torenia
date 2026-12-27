"""Rank passages with torenia 4B (v0.2.0 or v0.3.0). Supply either a local server or a model directory."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from torenia.decision import read_contract
from torenia.evaluation.predict import Record, ask, export_predictor
from torenia.relevance import MAX_INPUT_TOKENS, rank
from torenia.serve import require_server

EXAMPLE = {
    "question": "青谷図書館と白浜図書館の開館年はそれぞれ何年ですか。",
    "passages": [
        {
            "id": "hours",
            "source": "example.org",
            "title": "図書館の沿革",
            "text": "白浜図書館の休館日は毎週月曜日である。",
        },
        {"id": "year", "source": "example.org", "title": "図書館の沿革", "text": "青谷図書館は1987年に開館した。"},
    ],
}


def predictor(parser: argparse.ArgumentParser) -> tuple[argparse.Namespace, Callable[[Record], float | list[float]]]:
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--server", help="base URL of a relevance llama-server with context shifting disabled")
    source.add_argument("--export", type=Path, help="local relevance model directory")
    parser.add_argument("--device", default="cpu", help="device for --export")
    parser.add_argument("--bf16", action="store_true", help="keep the export weights in BF16 on supported devices")
    parser.add_argument("--input", type=Path, help="input JSON file (defaults to a fictional example)")
    parser.add_argument("--check-server", action="store_true", help="require the general alias from torenia serve")
    args = parser.parse_args()
    if args.check_server:
        require_server(parser, None if args.export else args.server, "general")
    if args.bf16 and not args.export:
        parser.error("--bf16 requires --export")

    def server_predict(record: Record) -> float | list[float]:
        return ask(args.server.rstrip("/"), record, max_tokens=MAX_INPUT_TOKENS)

    if args.export:
        if read_contract(args.export)["max_input_tokens"] != MAX_INPUT_TOKENS:
            parser.error("expected the 2,048-token relevance export")
        dtype = None
        if args.bf16:
            import torch

            dtype = torch.bfloat16
        predict = export_predictor(args.export, args.device, dtype=dtype)
    else:
        predict = server_predict
    return args, predict


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    args, predict = predictor(parser)
    data: dict[str, Any] = json.loads(args.input.read_text(encoding="utf-8")) if args.input else EXAMPLE
    if not isinstance(data, dict) or not {"question", "passages"} <= data.keys():
        parser.error("input needs question and passages")
    result = rank(data["question"], data["passages"], predict)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
