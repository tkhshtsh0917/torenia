"""Records with the instruction variants a generator model wrote, and the per-requirement records."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from torenia.jsonl import lines as jsonl_lines

from .answers import answered
from .fixed import state_of
from .shapes import PLACEHOLDER, PROTOCOL_V2, Record, Row, T, Variant


def load_variants(path: Path, polarity: str = "direct") -> dict[str, list[Variant]]:
    """Instruction variants by question type, after checking the fields a record needs.

    Args:
        path: the instructions file, one variant per line.
        polarity: which variants of the main question to keep: `direct`, `reversed` or `all`.
            Variants of the requirement question are always kept.

    Raises:
        ValueError: if a variant has an unknown question type or polarity, criteria other than
            `false` and `true`, or a placeholder that does not fit its question type.
    """
    by_type: dict[str, list[Variant]] = {}

    for line in jsonl_lines(path.read_text(encoding="utf-8")):
        v: Variant = json.loads(line)
        own_polarity = v.get("polarity", "direct")

        if v["question"] not in ("sufficient", "requirement") or own_polarity not in ("direct", "reversed"):
            raise ValueError(f"{v.get('id')}: unknown question type or polarity")

        needs_placeholder = v["question"] == "requirement"
        if set(v["criteria"]) != {"false", "true"} or v["instructions"].count(PLACEHOLDER) != needs_placeholder:
            raise ValueError(f"{v['id']}: criteria or the {PLACEHOLDER} placeholder do not fit the question type")

        if polarity == "all" or own_polarity == polarity or v["question"] == "requirement":
            by_type.setdefault(v["question"], []).append(v)

    return by_type


def choose(items: list[T], key: str) -> T:
    """Pick one item by a hash of `key`, so the choice is the same on every run."""
    return items[int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % len(items)]


def record_of(
    row: Row,
    record_id: str,
    variant: Variant,
    truth: bool,
    **meta: Any,
) -> Record:
    """One noul record. `truth` is the answer to the direct question; a reversed variant flips the target."""
    p = 1.0 if truth else 0.0
    if variant.get("polarity") == "reversed":
        p = 1 - p

    return {
        "id": record_id,
        "parent_id": row["group"],
        "group_id": row["group"],
        "subset": f"torenia/{row['domain']}",
        "input": {
            "state": state_of(row),
            "instructions": variant["instructions"],
            "type": "noul",
            "options": [dict(label=k, description=variant["criteria"][k]) for k in ("false", "true")],
        },
        "target": {"probabilities": [1 - p, p]},
        "metadata": {
            "protocol": PROTOCOL_V2,
            "label": row["label"],
            "kind": row["kind"],
            "question_kind": row["question_kind"],
            "split": row["split"],
            "form": row.get("form", "snippets"),
            "variant": variant["id"],
            "polarity": variant.get("polarity", "direct"),
            **meta,
            # The layer a result is reported by (torenia.evaluation.score). Rows of older settings have none.
            **({"question_style": row["question_style"]} if "question_style" in row else {}),
        },
    }


def requirement_records(row: Row, variants: dict[str, list[Variant]], requirements: str) -> list[Record]:
    """One record per requirement of the question (`all`), or for one requirement chosen by a hash (`one`).

    The end of a bridge is the whole question again, so only the requirements without `via` are asked. A twin
    whose question names the bridge entity itself asks for the end only: its link is not a requirement of the
    question (`supported` has no entry for it), and no record is added.
    """
    truth = answered(row)
    asked = [r for r in row["requirements"] if not r.get("via") and r["id"] in truth]
    if requirements == "one" and asked:
        asked = [choose(asked, row["id"] + "|requirement")]

    records = []
    for r in asked:
        record_id = f"{row['id']}#{r['id']}"
        phrase = r.get("phrase") or f"{r['entity']}の{r['qualifier']}{r['attribute']}"
        variant = choose(variants["requirement"], record_id)
        variant = dict(variant, instructions=variant["instructions"].replace(PLACEHOLDER, phrase))
        records.append(record_of(row, record_id, variant, truth[r["id"]], question="requirement", requirement=r["id"]))

    return records


def to_records(row: Row, variants: dict[str, list[Variant]], requirements: str | None = None) -> list[Record]:
    """The main record and, on request, one record per requirement.

    Args:
        row: an accepted row.
        variants: instruction variants by question type (`load_variants`).
        requirements: `all` adds a record for every requirement, `one` for a single requirement.

    Raises:
        ValueError: if the schema or target is unexpected, or the per-requirement answers
            contradict the row's label.
    """
    if row["schema"] != "torenia-row-v1" or float(row["target"]) not in (0.0, 1.0):
        raise ValueError(f"{row['id']}: unexpected schema or target")
    if all(answered(row).values()) != (row["target"] == 1.0):
        raise ValueError(f"{row['id']}: the per-requirement answers contradict the label")

    main_variant = choose(variants["sufficient"], row["id"])
    records = [record_of(row, row["id"], main_variant, row["target"] == 1.0, question="sufficient")]

    # A harmless second value leaves the comparison answered while the entity's own value is given twice;
    # whether that requirement alone is answered has no single answer, so the pair gets no such record.
    if requirements and not row["kind"].startswith("pair_variant_"):
        records += requirement_records(row, variants, requirements)

    return records
