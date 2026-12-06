"""One run's numbers for one set of weights, and the summary per recipe."""

from __future__ import annotations

import re
import statistics
from pathlib import Path

from torenia.evaluation.score import summarize

from .measures import Json, gap, is_sufficient, margins, order_stability, read_jsonl


def scored(run: Path, records_path: Path, tag: str) -> dict[str, Json] | None:
    path = run / f"{records_path.name.removesuffix('.jsonl')}.{tag}.pred.jsonl"
    return {r["id"]: r for r in read_jsonl(path)} if path.exists() else None


def evaluate(run: Path, tag: str, records: Path, order: Path | None, extra: list[Path]) -> Json:
    """The yardstick for one set of weights of one run."""
    rows = read_jsonl(records)
    pred = scored(run, records, tag)
    assert pred is not None
    z = {i: gap(r) for i, r in pred.items()}

    summary = summarize([(pred[r["id"]]["p"], is_sufficient(r), r["group_id"]) for r in rows], 0.5)
    out: Json = dict(
        false_stops=summary["false_stops"],
        missed_stops=summary["missed_stops"],
        group_accuracy=summary["group_accuracy"],
        nll=summary["nll"],
        margin=margins(rows, z),
    )

    if order is not None:
        changed = scored(run, order, tag)
        if changed is not None:
            out["order"] = order_stability(read_jsonl(order), z, {i: gap(r) for i, r in changed.items()})

    for path in extra:
        other = scored(run, path, tag)
        if other is not None:
            s = summarize([(other[r["id"]]["p"], is_sufficient(r), r["group_id"]) for r in read_jsonl(path)], 0.5)
            out[path.name.removesuffix(".jsonl")] = dict(
                n=s["n"], false_stops=s["false_stops"], missed_stops=s["missed_stops"]
            )

    return out


def by_recipe(report: dict[str, dict[str, Json]]) -> dict[str, Json]:
    """Mean and worst seed of the error counts, for runs named `<recipe>-s<seed>`."""
    grouped: dict[str, list[Json]] = {}
    for run, tags in report.items():
        match = re.fullmatch(r"(.+)-s\d+", run)
        if match:
            for tag, row in tags.items():
                grouped.setdefault(f"{match.group(1)}/{tag}", []).append(row)

    out: dict[str, Json] = {}
    for key, rows in sorted(grouped.items()):
        errors = [r["false_stops"] + r["missed_stops"] for r in rows]
        out[key] = dict(
            seeds=len(rows),
            false_stops_mean=round(statistics.fmean(r["false_stops"] for r in rows), 2),
            false_stops_worst=max(r["false_stops"] for r in rows),
            missed_stops_mean=round(statistics.fmean(r["missed_stops"] for r in rows), 2),
            errors_mean=round(statistics.fmean(errors), 2),
            errors_worst=max(errors),
            margin_negative_mean=round(statistics.fmean(r["margin"]["negative"] for r in rows), 2),
            margin_p05_mean=round(statistics.fmean(r["margin"]["p05"] for r in rows), 3),
            order_flips_mean=round(statistics.fmean(r["order"]["flips"] for r in rows), 2)
            if all("order" in r for r in rows)
            else None,
        )

    return out
