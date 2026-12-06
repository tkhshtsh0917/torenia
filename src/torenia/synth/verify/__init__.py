"""Have a verifier model judge the states blind, with vLLM (synthesis step 4).

The verifier reads the question and the shown evidence, without roles or labels, and answers with a
label and the passages it relies on. A program checks that every quoted passage exists in the source
it is assigned to. torenia.synth.accept then decides which states to keep.

Generation is batched through vLLM's offline engine. Completed IDs are appended chunk by chunk, so an
interrupted run resumes where it stopped.

    uv run torenia synth verify --input states.verifier.jsonl --model Qwen/Qwen3.8-27B \\
        --revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0 --instruction corrections --output runs/ver-qwen
"""

from __future__ import annotations

from .cli import build_parser, main
from .engine import NO_THINKING, QUANT, TEMPLATE, binding, code_digest, load_model, open_run
from .prompt import (
    CORRECTION_NOTE,
    FENCE,
    INSTRUCTION,
    INSTRUCTIONS,
    LABELS,
    MODELS,
    REASONING_END,
    REASONING_START,
    Prediction,
    State,
    cut_reasoning,
    listing,
    prompt,
    unfence,
    validate,
)
from .run import entry_of, judge, run, stats

__all__ = [
    "CORRECTION_NOTE",
    "FENCE",
    "INSTRUCTION",
    "INSTRUCTIONS",
    "LABELS",
    "MODELS",
    "NO_THINKING",
    "Prediction",
    "QUANT",
    "REASONING_END",
    "REASONING_START",
    "State",
    "TEMPLATE",
    "binding",
    "build_parser",
    "code_digest",
    "cut_reasoning",
    "entry_of",
    "judge",
    "listing",
    "load_model",
    "main",
    "open_run",
    "prompt",
    "run",
    "stats",
    "unfence",
    "validate",
]
