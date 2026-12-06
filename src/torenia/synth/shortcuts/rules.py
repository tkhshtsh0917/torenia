"""The rows, and the string rules that decide a row without understanding it."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from torenia.jsonl import lines as jsonl_lines

Row = dict[str, Any]


def read(path: Path) -> list[Row]:
    return [json.loads(line) for line in jsonl_lines(Path(path).read_text(encoding="utf-8"))]


def matches(row: Row, requirement: dict[str, Any]) -> list[dict[str, Any]]:
    """Snippets whose title or text holds the requirement's key, attribute and qualifier verbatim."""
    qualifier = requirement["qualifier"].removesuffix("の")
    wanted = (requirement["key"], requirement["attribute"], qualifier)

    return [e for e in row["evidence"] if all(s in e["title"] + e["text"] for s in wanted)]


def verbatim(row: Row) -> bool:
    return all(matches(row, r) for r in row["requirements"])


def verbatim_unique(row: Row) -> bool:
    return all(len(matches(row, r)) == 1 for r in row["requirements"])


def text_of(row: Row, with_question: bool) -> str:
    """The text the linear model reads: the evidence, with or without the question."""
    evidence = "\n".join(f"{e['site']}|{e['title']}|{e['text']}" for e in row["evidence"])
    return (row["question"] + "\n" + evidence) if with_question else evidence


def family(kind: str) -> str:
    """The contrast kind without the requirement it concerns."""
    # missing_r1_link_absent has no '_to_' part and is its own family.
    if kind.startswith("missing") and "_to_" in kind:
        return "missing_to_" + kind.split("_to_")[1]

    return kind
