#!/usr/bin/env python3
"""Make the stop decision with a Transformers export, without llama.cpp: the prompt, then one forward pass.

`torenia.decision.DecisionModel` renders the prompt exactly as in training (the contract in the export's
`decision-inference.json`), runs the model once, and reads the probabilities from the output-head rows of
the candidate codes. A served GGUF of the same export gives the same probabilities up to quantization
(`torenia check gguf` checks this). Needs the `model` dependency group (torch, transformers, tokenizers):

    uv sync --locked --group model
    uv run python examples/decide_with_transformers.py --export RUN/export --device cuda
    uv run python examples/decide_with_transformers.py --export RUN/export --device cpu --show-prompt

The made-up state is the one of `ask_llama_server.py`; `--state` asks another one (a JSON file holding
`question` and `evidence`). An input longer than the contract allows is refused, never cut.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ask_llama_server import EXAMPLE, decision_record

from torenia.decision import DecisionModel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--export", type=Path, required=True, help="export directory (decision-inference.json)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--state", type=Path, help="JSON file with `question` and `evidence`")
    parser.add_argument("--show-prompt", action="store_true", help="print the prompt the model reads")
    args = parser.parse_args()

    state = json.loads(args.state.read_text(encoding="utf-8")) if args.state else EXAMPLE
    inp = decision_record(state)["input"]
    model = DecisionModel(args.export, device=args.device)

    if args.show_prompt:
        print(model.render(inp))

    out = model.predict(inp)
    labels = [option["label"] for option in inp["options"]]
    print(f"input tokens: {out['input_tokens']} of {model.contract['max_input_tokens']}")
    for label, probability in zip(labels, out["probabilities"], strict=True):
        print(f"{label:>5}: {probability:.3f}")


if __name__ == "__main__":
    main()
