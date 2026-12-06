"""Writing the evidence of every setting with a generator model, with checks and repairs."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from time import perf_counter
from typing import Any

from torenia.jsonl import resume_rows
from torenia.synth.settings import Setting

from .attempts import write_chunk
from .engine import bind, load
from .instruction import INSTRUCTION
from .shapes import Entry
from .snippets import real_issues


def run(args: argparse.Namespace, rows: list[Setting]) -> None:
    """Generate for the settings that are not done yet, and write the manifest, the generations and a summary.

    The output directory belongs to one run configuration. A second call with the same configuration
    resumes; a different configuration is refused.

    Raises:
        ValueError: if the configuration differs.
    """
    revision = bind(args, INSTRUCTION)

    results = args.output / "generations.jsonl"
    records: list[Entry] = resume_rows(results)
    done = {r["id"] for r in records}
    pending = [row for row in rows if row["id"] not in done]
    # Settings first, then their twins, which take over the finished snippets and add a question.
    pending.sort(key=lambda row: "twin_of" in row)
    load_seconds = None

    if pending:
        start = perf_counter()
        llm = load(args, revision)
        load_seconds = perf_counter() - start
        write_all(llm, args, pending, records, results, len(rows))

    report = summarize(records)
    chunks = {(r["chunk_seconds"], r["chunk_size"]) for r in records}
    report.update(
        load_seconds=load_seconds,
        generation_seconds=sum(s for s, _ in chunks),
        output_tokens=sum(r["output_tokens"] for r in records),
    )

    (args.output / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


def write_all(
    llm: Any, args: argparse.Namespace, pending: list[Setting], records: list[Entry], results: Path, total: int
) -> None:
    """Write the pending settings chunk by chunk, appending each finished chunk to `results`.

    A chunk never mixes settings and twins: twins start from the snippets of their finished settings.
    """
    first_twin = next((i for i, row in enumerate(pending) if "twin_of" in row), len(pending))
    written = {r["id"]: r["output"] for r in records if "output" in r}

    with results.open("a", encoding="utf-8") as stream:
        for begin in [*range(0, first_twin, args.chunk), *range(first_twin, len(pending), args.chunk)]:
            chunk = pending[begin : min(begin + args.chunk, first_twin if begin < first_twin else len(pending))]
            entries, elapsed = write_chunk(llm, args, chunk, written)

            for row in chunk:
                entry = finished(entries[row["id"]], elapsed, len(chunk))
                stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
                records.append(entry)
                if "output" in entry:
                    written[entry["id"]] = entry["output"]

            stream.flush()
            os.fsync(stream.fileno())
            print(f"{len(records)}/{total} done, chunk {elapsed:.1f}s", flush=True)


def finished(entry: Entry, elapsed: float, size: int) -> Entry:
    """The entry as written, with its chunk's timing, its token count and how its first attempt ended."""
    if "question" not in entry.get("output", {"question": None}):
        entry.pop("output")  # a twin whose question never parsed has nothing to build states from
    entry.update(
        chunk_seconds=elapsed,
        chunk_size=size,
        output_tokens=sum(a["output_tokens"] for a in entry["attempts"]),
        finish=entry["attempts"][0]["finish"] if entry["attempts"] else "skipped",
    )

    return entry


def summarize(records: list[Entry]) -> dict[str, Any]:
    """Settings that parsed, settings with no issue, and issue counts by kind."""
    kinds: dict[str, int] = {}
    for r in records:
        for where, kind, _ in r.get("issues", []):
            kind = f"{'question' if where == 'question' else 'snippet'}: {kind}"
            kinds[kind] = kinds.get(kind, 0) + 1

    def clean(r: Entry) -> bool:
        return "issues" in r and not real_issues(r)

    return dict(
        total=len(records),
        parsed=sum("output" in r for r in records),
        clean_first=sum(len(r.get("attempts", [None])) == 1 and clean(r) for r in records),
        clean=sum(clean(r) for r in records),
        truncated=sum(r["finish"] == "length" for r in records),
        issues=dict(sorted(kinds.items())),
    )
