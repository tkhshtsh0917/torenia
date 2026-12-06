"""Judging the states chunk by chunk, with a summary of the answers."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from time import perf_counter
from typing import Any

from .engine import NO_THINKING, TEMPLATE, load_model, open_run
from .prompt import State, cut_reasoning, prompt, unfence, validate


def stats(records: list[dict[str, Any]], gold: dict[str, State]) -> dict[str, int]:
    """How many answers are valid, agree with the constructed label, or stop wrongly."""
    counts: Counter[str] = Counter()

    for r in records:
        row = gold[r["id"]]
        counts["total"] += 1

        prediction = r.get("prediction")
        if prediction is None:
            counts["invalid"] += 1
            continue

        counts["valid"] += 1
        guessed = prediction["label"]
        counts["correct"] += guessed == row["label"]
        counts["wrong_stop"] += guessed == "sufficient" and row["label"] != "sufficient"

    return dict(counts)


def entry_of(args: argparse.Namespace, row: State, output: Any, elapsed: float, size: int) -> dict[str, Any]:
    """One answer as written to predictions.jsonl, with its prediction or the reason it is invalid.

    Raises:
        ValueError: if the prompt left too little room for the answer.
    """
    decoded = output.outputs[0].text.strip()
    entry: dict[str, Any] = dict(
        id=row["id"],
        chunk_seconds=elapsed,
        chunk_size=size,
        input_tokens=len(output.prompt_token_ids),
        output_tokens=len(output.outputs[0].token_ids),
        raw=decoded,
    )
    if entry["input_tokens"] > args.max_model_len - args.max_new_tokens:
        raise ValueError(f"Input overflow: {row['id']}")

    body, entry["reasoning_cut"] = cut_reasoning(decoded) if args.model in TEMPLATE else (decoded, False)
    body, entry["fenced"] = unfence(body)
    try:
        entry["prediction"] = validate(body, row["evidence"])
    except ValueError as error:
        entry["error"] = str(error)

    return entry


def chat_texts(args: argparse.Namespace, tokenizer: Any, chunk: list[State]) -> list[str]:
    """The verifier's chat prompt for each state, rendered with the model's own template."""
    template = TEMPLATE.get(args.model, NO_THINKING)

    return [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt(row, args.instruction)}],
            tokenize=False,
            add_generation_prompt=True,
            **template,
        )
        for row in chunk
    ]


def judge(args: argparse.Namespace, llm: Any, pending: list[State], records: list[dict[str, Any]], total: int) -> None:
    """Answer the pending states chunk by chunk, appending each chunk to predictions.jsonl as it is done."""
    from vllm import SamplingParams

    params = SamplingParams(
        temperature=0.0, max_tokens=args.max_new_tokens, skip_special_tokens=args.model not in TEMPLATE
    )
    tokenizer = llm.get_tokenizer()

    with (args.output / "predictions.jsonl").open("a", encoding="utf-8") as stream:
        for begin in range(0, len(pending), args.chunk):
            chunk = pending[begin : begin + args.chunk]
            texts = chat_texts(args, tokenizer, chunk)

            start = perf_counter()
            outputs = llm.generate(texts, params, use_tqdm=False)
            elapsed = perf_counter() - start

            for row, output in zip(chunk, outputs, strict=True):
                entry = entry_of(args, row, output, elapsed, len(chunk))
                stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
                records.append(entry)

            stream.flush()
            os.fsync(stream.fileno())
            print(f"{len(records)}/{total} done, chunk {elapsed:.1f}s", flush=True)


def run(args: argparse.Namespace, rows: list[State]) -> None:
    """Judge the states that are not done yet, and write the manifest, the predictions and a summary."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Select a GPU runtime")

    bound, records = open_run(args, rows, torch.cuda.get_device_name())
    done = {r["id"] for r in records}
    pending = [row for row in rows if row["id"] not in done]
    load_seconds = None
    if pending:
        print(bound["device"], flush=True)
        start = perf_counter()
        llm = load_model(args, bound["revision"])
        load_seconds = perf_counter() - start
        judge(args, llm, pending, records, len(rows))

    report: dict[str, Any] = dict(stats(records, {row["id"]: row for row in rows}))
    chunks = {(r["chunk_seconds"], r["chunk_size"]) for r in records}
    report.update(
        load_seconds=load_seconds,
        generation_seconds=sum(s for s, _ in chunks),
        device_bytes_in_use=torch.cuda.device_memory_used() if pending else None,
    )

    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))
