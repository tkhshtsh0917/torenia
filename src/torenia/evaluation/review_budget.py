"""Compare three review policies offline on one batch of judged rankings."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from torenia.outputs import refuse_existing, write_new


@dataclass(frozen=True)
class _Question:
    key: str
    scores: dict[str, float]  # insertion order is descending score, then original rank
    relevant: set[str]
    missing: list[str]
    edits: int

    @property
    def half(self) -> int:
        return (len(self.scores) + 1) // 2

    @property
    def floor(self) -> int:
        return (len(self.scores) + 3) // 4


def _object(value: Any, fields: str, optional: str = "") -> dict[str, Any]:
    required = set(fields.split())
    if not isinstance(value, dict) or not required <= value.keys() <= required.union(optional.split()):
        raise ValueError(f"expected fields {fields}" + (f" and optional {optional}" if optional else ""))
    return value


def _id(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expected a nonempty string")
    return value


def _label(value: Any) -> int | None:
    if value is not None and (type(value) is not int or value not in (0, 1)):
        raise ValueError("judgments must be 0, 1 or null")
    return value


def _scores(hits: Any) -> dict[str, float]:
    if not isinstance(hits, list) or not hits:
        raise ValueError("expected a nonempty list of hits")
    ordered = []
    for hit in hits:
        _object(hit, "id original_rank score")
        score, rank = hit["score"], hit["original_rank"]
        if type(rank) is not int:
            raise ValueError("original_rank must be an integer")
        if type(score) is not int and (type(score) is not float or not math.isfinite(score)):
            raise ValueError("score must be a finite number")
        ordered.append((-score, rank, _id(hit["id"])))
    if sorted(rank for _, rank, _ in ordered) != list(range(1, len(hits) + 1)):
        raise ValueError("original ranks must run from 1 to the number of hits")
    scores = {uid: -neg for neg, _, uid in sorted(ordered)}
    if len(scores) != len(hits):
        raise ValueError("duplicate passage ID")
    return scores


def _labels(judgments: Any, ids: Collection[str]) -> dict[str, int | None]:
    if not isinstance(judgments, dict) or not judgments.keys() <= set(ids):
        raise ValueError("expected judgments keyed by passage IDs from this question")
    return {uid: _label(judgments.get(uid)) for uid in ids}


def _question(row: Any) -> _Question:
    obj = _object(row, "question_id hits judgments", "corrections")
    key = _id(obj["question_id"])
    hits = obj["hits"]
    scores = _scores(hits)
    labels = _labels(obj["judgments"], scores)
    edits = obj.get("corrections", [])
    if not isinstance(edits, list):
        raise ValueError("corrections must be a list")
    versions: Counter[str] = Counter()
    for edit in edits:
        _object(edit, "id revision previous judgment")
        uid = _id(edit["id"])
        rev = edit["revision"]
        new = _label(edit["judgment"])
        if (
            uid not in labels
            or type(rev) is not int
            or rev != versions[uid] + 1
            or _label(edit["previous"]) != labels[uid]
            or new == labels[uid]
        ):
            raise ValueError("unknown passage, stale revision or invalid correction")
        labels[uid] = new
        versions[uid] += 1
    return _Question(
        key,
        scores,
        {uid for uid, v in labels.items() if v == 1},
        [uid for uid, v in labels.items() if v is None],
        len(edits),
    )


def _allocate(questions: list[_Question]) -> dict[str, dict[str, int]]:
    """Only the shorter proposed prefixes can release slots in the confirmed replay."""
    equal = {q.key: q.half for q in questions}
    score = {q.key: q.floor for q in questions}
    optional = sorted(
        (-value, q.key, i) for q in questions for i, value in enumerate(q.scores.values()) if i >= q.floor
    )
    extras = []
    for _, key, i in optional[: sum(equal.values()) - sum(score.values())]:
        score[key] += 1
        if i >= equal[key]:
            extras.append(key)
    confirmed = equal.copy()
    for q in questions:
        limit = score[q.key]
        if limit < q.half and any(uid in q.relevant for uid in list(q.scores)[:limit]):
            confirmed[q.key] = limit
    released = sum(equal.values()) - sum(confirmed.values())
    for key in extras[:released]:
        confirmed[key] += 1
    return {"equal": equal, "score": score, "confirmed": confirmed}


def _measure(
    questions: list[_Question], sizes: dict[str, int], details: list[dict[str, Any]] | None, name: str
) -> dict[str, Any]:
    found = added = lost = negative_reviews = 0
    improved = worse = severe = 0
    zero = new_zero = rescued = full = 0
    recalls = []
    for i, q in enumerate(questions):
        size = sizes[q.key]
        ids = list(q.scores)
        baseline = q.relevant.intersection(ids[: q.half])
        selected = q.relevant.intersection(ids[:size])
        gain = len(selected) - len(baseline)
        if q.relevant:
            recalls.append(len(selected) / len(q.relevant))
            zero += int(not selected)
            full += int(len(selected) == len(q.relevant))
        else:
            negative_reviews += size
        found += len(selected)
        # Both policies take prefixes of the same ranking, so only one side can gain IDs.
        added += max(0, gain)
        lost += max(0, -gain)
        improved += int(gain > 0)
        worse += int(gain < 0)
        severe += int(gain < 0 and -gain * 2 >= len(baseline))
        new_zero += int(bool(baseline) and not selected)
        rescued += int(not baseline and bool(selected))
        if details is not None:
            details[i][name] = {
                "reviewed": size,
                "found": len(selected),
                "delta": gain,
                "lost_ids": sorted(baseline - selected),
                "added_ids": sorted(selected - baseline),
            }
    total = sum(len(q.relevant) for q in questions)
    return {
        "reviewed": sum(sizes.values()),
        "found": found,
        "missed": total - found,
        "recall": found / total if total else None,
        "macro_recall": math.fsum(recalls) / len(recalls) if recalls else None,
        "added": added,
        "lost": lost,
        "net": added - lost,
        "improved": improved,
        "unchanged": len(questions) - improved - worse,
        "worse": worse,
        "worse_rate": worse / len(recalls) if recalls else None,
        "lost_half_or_more": severe,
        "zero": zero,
        "new_zero": new_zero,
        "rescued": rescued,
        "full": full,
        "reviews_without_positives": negative_reviews,
    }


def audit(batch: dict[str, Any], *, details: bool = False) -> dict[str, Any]:
    """Replay saved judgments. A single missing judgment withholds the batch comparison."""
    obj = _object(batch, "batch_id model_id instruction questions")
    for field in ("batch_id", "model_id", "instruction"):
        _id(obj[field])
    rows = obj["questions"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("expected a nonempty list of questions")
    unique: dict[str, _Question] = {}
    for i, row in enumerate(rows, 1):
        try:
            q = _question(row)
            if q.key in unique:
                raise ValueError("duplicate question ID")
            unique[q.key] = q
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"question {i}: {exc}") from exc
    questions = [unique[k] for k in sorted(unique)]
    missing = sum(len(q.missing) for q in questions)
    result: dict[str, Any] = {
        "schema": "torenia.review-audit.v1",
        "batch_id": obj["batch_id"],
        "model_id": obj["model_id"],
        "status": "incomplete" if missing else "complete",
        "questions": len(questions),
        "candidates": sum(len(q.scores) for q in questions),
        "budget": sum(q.half for q in questions),
        "corrections": sum(q.edits for q in questions),
        "missing": missing,
        "incomplete_questions": sum(bool(q.missing) for q in questions),
        "policies": None,
    }
    if missing:
        if details:
            result["details"] = [{"question_id": q.key, "missing_ids": q.missing} for q in questions if q.missing]
        return result
    result["positives"] = sum(len(q.relevant) for q in questions)
    result["positive_questions"] = sum(bool(q.relevant) for q in questions)
    rows_out: list[dict[str, Any]] | None = None
    if details:
        rows_out = [
            {"question_id": q.key, "candidates": len(q.scores), "positives": len(q.relevant)} for q in questions
        ]
        result["details"] = rows_out
    result["policies"] = {
        name: _measure(questions, sizes, rows_out, name) for name, sizes in _allocate(questions).items()
    }
    return result


def _distinct(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="one JSON batch of rankings and judgments")
    parser.add_argument("--output", type=Path, help="new JSON report (default: stdout)")
    parser.add_argument(
        "--details", action="store_true", help="include question IDs and changed or missing passage IDs"
    )
    args = parser.parse_args()
    try:
        refuse_existing(args.output)
        batch = json.loads(args.input.read_text(encoding="utf-8"), object_pairs_hook=_distinct)
        result = audit(batch, details=args.details)
        text = json.dumps(result, indent=2, allow_nan=False) + "\n"
        if args.output is None:
            print(text, end="")
        else:
            write_new(args.output, text)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if result["status"] == "incomplete":
        parser.exit(1, "Incomplete judgments. Comparison withheld. Use --details to locate gaps.\n")
