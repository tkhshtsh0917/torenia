"""Loading the generator model with vLLM, and the run configuration a resumed run must match."""

from __future__ import annotations

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from typing import Any

from torenia.synth import vocabulary

from .shapes import PROMPT_VERSION


def code_digest() -> str:
    """The SHA-256 of the evidence package's source, in file-name order."""
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()


def configuration(args: argparse.Namespace, instruction: str, revision: str) -> dict[str, Any]:
    """Everything that decides what a run writes. A resumed run must have the same."""
    import torch

    return dict(
        model=args.model,
        revision=revision,
        engine="vllm",
        prompt_version=PROMPT_VERSION,
        prompt_sha256=hashlib.sha256(instruction.encode()).hexdigest(),
        data=hashlib.sha256(args.input.read_bytes()).hexdigest(),
        runner=code_digest(),
        device=torch.cuda.get_device_name(),
        quantization=args.quantization,
        temperature=args.temperature,
        speculative=args.speculative_config,
        attention_backend=args.attention_backend,
        top_p=args.top_p,
        max_new_tokens=args.max_new_tokens,
        max_num_seqs=args.max_num_seqs,
        repairs=args.repairs,
        vocabulary=vocabulary.digest(),
        limit=args.limit,
        versions={n: version(n) for n in ("vllm", "torch", "transformers")},
    )


def bind(args: argparse.Namespace, instruction: str) -> str:
    """Write the manifest of a new run, or check that a resumed run is the same. Returns the revision.

    Raises:
        ValueError: if the output directory belongs to a different run configuration.
    """
    from huggingface_hub import model_info

    args.output.mkdir(parents=True, exist_ok=True)
    meta_path = args.output / "manifest.json"
    prefix = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None
    revision: str = args.revision or (prefix["revision"] if prefix else model_info(args.model).sha)

    bound = configuration(args, instruction, revision)
    if prefix and prefix != bound:
        raise ValueError("This output belongs to a different run configuration")
    if not prefix:
        meta_path.write_text(json.dumps(bound, indent=2) + "\n", encoding="utf-8")

    return revision


# Linear and MoE weights quantized to MXFP4 at load time, activations kept in bf16; encoders left as they are.
MXFP4: dict[str, Any] = dict(
    quantization="online",
    quantization_config={
        "linear": {"weight": "mxfp4", "activation": None},
        "moe": {"weight": "mxfp4", "activation": None},
        "ignore": ["re:.*(visual|vision|audio|multi_modal).*"],
    },
)


def load(args: argparse.Namespace, revision: str) -> Any:
    """The vLLM engine for the run's model."""
    from vllm import LLM

    quant = MXFP4 if args.quantization == "mxfp4-w4a16" else {}
    optional: dict[str, Any] = {}
    if args.speculative_config:
        optional["speculative_config"] = json.loads(args.speculative_config)
    if args.attention_backend:
        optional["attention_backend"] = args.attention_backend

    return LLM(
        model=args.model,
        revision=revision,
        tokenizer_revision=revision,
        **quant,
        dtype="bfloat16",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=0.90,
        max_num_seqs=args.max_num_seqs,
        language_model_only=True,
        seed=0,
        **optional,
    )
