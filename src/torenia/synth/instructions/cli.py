"""Ask the generator model for wordings, and write the accepted and rejected ones."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path
from typing import Any

from .checks import collect, review
from .spec import MODELS, PROMPT_VERSIONS, SPEC, Variant, prompt, prompt_sha256, schema


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=sys.modules[__package__].__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--revision")
    parser.add_argument("--tag", required=True, help="prefix of the variant IDs, e.g. train or eval")
    parser.add_argument("--spec", choices=tuple(PROMPT_VERSIONS), default="base", help="rules: with the decision rules")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sufficient", type=int, default=10)
    parser.add_argument("--reversed", type=int, default=4)
    parser.add_argument("--requirement", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--attention-backend")
    parser.add_argument("--dry-run", action="store_true", help="print the prompts and stop")

    return parser


def load_model(args: argparse.Namespace, revision: str) -> Any:
    from vllm import LLM

    optional = {"attention_backend": args.attention_backend} if args.attention_backend else {}
    return LLM(
        model=args.model,
        revision=revision,
        tokenizer_revision=revision,
        dtype="bfloat16",
        max_model_len=6144 if args.spec == "base" else 16384,
        gpu_memory_utilization=0.90,
        language_model_only=True,
        seed=0,
        max_num_seqs=16,
        **optional,
    )


def sampling(args: argparse.Namespace, count: int, attempt: int) -> Any:
    """vLLM's sampling for one attempt: the answer must be JSON of `count` variants, and each attempt has its seed."""
    from vllm import SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    return SamplingParams(
        temperature=args.temperature,
        top_p=0.95,
        max_tokens=4096 if args.spec == "base" else 12288,
        seed=attempt,
        structured_outputs=StructuredOutputsParams(json=schema(count)),
    )


def ask(
    args: argparse.Namespace, llm: Any, job: tuple[str, str, int], seen: set[str], provenance: dict[str, Any]
) -> tuple[list[Variant], list[dict[str, Any]]]:
    """The accepted variants of one question and polarity, and the rejected ones.

    Asks again with another seed until enough distinct variants pass the form check, at most four times.
    """
    question, polarity, count = job
    text = llm.get_tokenizer().apply_chat_template(
        [{"role": "user", "content": prompt(question, polarity, count, args.spec)}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    rows: list[Variant] = []
    rejected: list[dict[str, Any]] = []
    for attempt in range(4):
        if len(rows) >= count:
            break
        raw = llm.generate([text], [sampling(args, count, attempt)], use_tqdm=False)[0].outputs[0].text

        good, bad = collect(raw, question, polarity, args.tag, seen, provenance | {"seed": attempt}, args.spec)
        rows += good[: count - len(rows)]
        rejected += bad

    return rows, rejected


def write(
    args: argparse.Namespace, rows: list[Variant], rejected: list[dict[str, Any]], manifest: dict[str, Any]
) -> None:
    """The variants, the sheet to review them, the rejected ones, and the manifest."""
    with (args.output / "instructions.jsonl").open("x", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    (args.output / "review.md").write_text(review(rows), encoding="utf-8")
    (args.output / "rejected.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rejected), encoding="utf-8"
    )

    manifest["output_sha256"] = hashlib.sha256((args.output / "instructions.jsonl").read_bytes()).hexdigest()
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False))


def main() -> None:
    args = build_parser().parse_args()
    counts = (args.sufficient, args.reversed, args.requirement)
    jobs = [(q, p, n) for (q, p), n in zip(SPEC, counts, strict=True) if n]
    if args.dry_run:
        for q, p, n in jobs:
            print(f"--- {q}/{p}\n{prompt(q, p, n, args.spec)}\n")
        return

    import torch
    import vllm  # noqa: F401  (fail before the output directory exists when vLLM is not installed)
    from huggingface_hub import model_info

    revision = args.revision or model_info(args.model).sha
    args.output.mkdir(parents=True, exist_ok=False)
    llm = load_model(args, revision)
    spec = dict(prompt_version=PROMPT_VERSIONS[args.spec], prompt_sha256=prompt_sha256(args.spec))
    provenance = dict(model=args.model, revision=revision, **spec)

    rows: list[Variant] = []
    rejected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for job in jobs:
        good, bad = ask(args, llm, job, seen, provenance)
        rows += good
        rejected += bad

    manifest = dict(
        provenance,
        tag=args.tag,
        device=torch.cuda.get_device_name(),
        temperature=args.temperature,
        counts={f"{q}/{p}": sum(r["question"] == q and r["polarity"] == p for r in rows) for q, p, _ in jobs},
        rejected=len(rejected),
        versions={n: version(n) for n in ("vllm", "torch", "transformers")},
    )
    write(args, rows, rejected, manifest)
