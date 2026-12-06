"""The model in vLLM, and the run directory bound to one configuration."""

from __future__ import annotations

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from typing import Any

from torenia.jsonl import resume_rows

from .prompt import State

# Chat-template switches that turn reasoning off. Inkling's minimum effort does not fully disable it,
# so its raw output keeps special tokens and the reasoning part is cut before validation.
TEMPLATE: dict[str, dict[str, Any]] = {"thinkingmachines/Inkling-2-Mini": {"reasoning_effort": "none"}}


NO_THINKING: dict[str, Any] = {"enable_thinking": False}


# vLLM 0.34 dropped bitsandbytes. mxfp4-w4a16 quantizes linear weights to MXFP4 at load
# time and keeps activations in bf16, so the Marlin kernel runs on Ada (L4).
# Encoders are left unquantized (language_model_only skips them at run time).
QUANT: dict[str, dict[str, Any]] = {
    "none": {},
    "fp8": dict(quantization="fp8"),
    "mxfp4-w4a16": dict(
        quantization="online",
        quantization_config={
            "linear": {"weight": "mxfp4", "activation": None},
            "moe": {"weight": "mxfp4", "activation": None},
            "ignore": ["re:.*(visual|vision|audio|multi_modal).*"],
        },
    ),
}


def code_digest() -> str:
    """The hash of the verifier's code, recorded in the manifest."""
    package = Path(__file__).parent
    digest = hashlib.sha256()
    for path in sorted(package.glob("*.py")):
        digest.update(path.name.encode() + b"\0" + path.read_bytes())

    return digest.hexdigest()


def binding(args: argparse.Namespace, revision: str, device: str) -> dict[str, Any]:
    """Everything that identifies a run. A run directory is bound to it and refuses another configuration."""
    optional = {"instruction": args.instruction} if args.instruction != "v1" else {}

    return dict(
        model=args.model,
        revision=revision,
        engine="vllm",
        data=hashlib.sha256(args.input.read_bytes()).hexdigest(),
        runner=code_digest(),
        device=device,
        quantization=args.quantization,
        dtype=args.dtype,
        max_model_len=args.max_model_len,
        max_new_tokens=args.max_new_tokens,
        max_num_seqs=args.max_num_seqs,
        limit=args.limit,
        speculative=args.speculative_config,
        template=TEMPLATE.get(args.model, NO_THINKING),
        attention_backend=args.attention_backend,
        **optional,
        versions={name: version(name) for name in ("vllm", "torch", "transformers")},
    )


def open_run(args: argparse.Namespace, rows: list[State], device: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Bind the output directory to this run's configuration, and read the answers it already holds.

    Raises:
        ValueError: if the directory belongs to another configuration, or holds answers to unknown states.
    """
    from huggingface_hub import model_info

    args.output.mkdir(parents=True, exist_ok=True)
    meta_path = args.output / "manifest.json"
    prefix = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None
    revision = args.revision or (prefix["revision"] if prefix else model_info(args.model).sha)

    bound = binding(args, revision, device)
    if prefix and prefix != bound:
        raise ValueError("This output belongs to a different run configuration")
    if not prefix:
        meta_path.write_text(json.dumps(bound, indent=2) + "\n", encoding="utf-8")

    results = args.output / "predictions.jsonl"
    records = resume_rows(results)
    done = {r["id"] for r in records}
    if len(done) != len(records) or not done <= {r["id"] for r in rows}:
        raise ValueError("Invalid completed IDs")

    return bound, records


def load_model(args: argparse.Namespace, revision: str) -> Any:
    """The model in vLLM, greedy and with a fixed seed."""
    from vllm import LLM

    optional: dict[str, Any] = {}
    if args.speculative_config:
        optional["speculative_config"] = json.loads(args.speculative_config)
    if args.attention_backend:
        optional["attention_backend"] = args.attention_backend

    return LLM(
        model=args.model,
        revision=revision,
        tokenizer_revision=revision,
        **QUANT[args.quantization],
        dtype=args.dtype,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=args.enforce_eager,
        max_num_seqs=args.max_num_seqs,
        language_model_only=True,
        seed=0,
        **optional,
    )
