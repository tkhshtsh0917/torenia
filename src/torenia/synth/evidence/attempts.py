"""Writing one chunk of settings: a first attempt for every key, then repairs of the keys that fail."""

from __future__ import annotations

import argparse
import hashlib
import json
from time import perf_counter
from typing import Any

from torenia.synth.settings import Setting

from .prompt import keys_of, prompt
from .schema import schema
from .shapes import Entry, Output
from .snippets import check, failing


def twin_start(output: Output | None) -> Entry:
    """What a twin starts from: the snippets its setting got, without the question; or an error without them."""
    if output is None:
        return dict(error="the setting of this twin has no output", skipped=True)

    return dict(output={k: v for k, v in output.items() if k != "question"})


def seed_of(row: Setting, model: str) -> int:
    return int(hashlib.sha256(f"{row['id']}|{model}".encode()).hexdigest()[:8], 16)


def write_chunk(
    llm: Any, args: argparse.Namespace, chunk: list[Setting], written: dict[str, Output]
) -> tuple[dict[str, Entry], float]:
    """The entries of a chunk and the seconds spent generating.

    Attempt 0 writes everything; later attempts rewrite only the keys that failed the check.
    """
    entries: dict[str, Entry] = {
        row["id"]: dict(id=row["id"], seed=seed_of(row, args.model), attempts=[]) for row in chunk
    }
    for row in chunk:
        if "twin_of" in row:
            entries[row["id"]].update(twin_start(written.get(row["twin_of"])))
    elapsed = 0.0

    for attempt in range(args.repairs + 1):
        work = [(row, keys_of(row) if attempt == 0 else failing(entries[row["id"]], row)) for row in chunk]
        work = [(row, keys) for row, keys in work if not entries[row["id"]].get("skipped")]
        work = [(row, keys) for row, keys in work if keys]
        if not work:
            break

        start = perf_counter()
        outputs = llm.generate(*requests(llm, args, work, attempt), use_tqdm=False)
        elapsed += perf_counter() - start

        for (row, keys), output in zip(work, outputs, strict=True):
            take(entries[row["id"]], row, keys, output)

    return entries, elapsed


def requests(
    llm: Any, args: argparse.Namespace, work: list[tuple[Setting, list[str]]], attempt: int
) -> tuple[list[str], list[Any]]:
    """The chat texts and the sampling parameters of one attempt."""
    from vllm import SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    tokenizer = llm.get_tokenizer()
    texts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt(row, keys)}], tokenize=False, add_generation_prompt=True,
            enable_thinking=False,
        )
        for row, keys in work
    ]  # fmt: skip
    params = [
        SamplingParams(
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_new_tokens,
            seed=seed_of(row, args.model) + attempt,
            structured_outputs=StructuredOutputsParams(json=schema(row, keys)),
        )
        for row, keys in work
    ]
    return texts, params


def take(entry: Entry, row: Setting, keys: list[str], output: Any) -> None:
    """Record an attempt, merge what parsed into the entry's output and check it again."""
    raw = output.outputs[0].text
    entry["attempts"].append(
        dict(
            keys=keys,
            raw=raw,
            input_tokens=len(output.prompt_token_ids),
            output_tokens=len(output.outputs[0].token_ids),
            finish=output.outputs[0].finish_reason,
        )
    )

    try:
        parsed = json.loads(raw)
        entry["output"] = (entry["output"] | parsed) if "output" in entry else parsed
        entry["issues"] = check(row, entry["output"])
    except (ValueError, KeyError, TypeError) as error:
        entry["error"] = f"{type(error).__name__}: {error}"
