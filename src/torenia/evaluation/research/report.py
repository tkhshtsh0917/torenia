"""Summarize completed research arms on the same questions. Never read a partial arm as complete."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from . import questions
from .journal import Json, key
from .rounds import trajectory


def tally(rows: list[Json], rounds: int) -> Json:
    n = len(rows)
    out: Json = {
        "n": n,
        "mean_searches": sum(len(r["trace"]) for r in rows) / n,
        "limit": sum(r["reason"] == "limit" for r in rows),
        "no_citations": sum(not r["citations"] for r in rows),
        "empty_searches": sum(not t["documents"] for r in rows for t in r["trace"]),
    }
    graded = [r for r in rows if "grade" in r]
    if graded:
        early = [r for r in graded if len(r["trace"]) < rounds]
        out.update(
            graded=len(graded),
            grades=dict(Counter(r["grade"] for r in graded)),
            early_graded=len(early),
            early_not_correct=sum(r["grade"] != "correct" for r in early),
        )
    return out


def paired(before: list[Json], after: list[Json]) -> Json:
    """Compare completed runs by question. Extra searches can also lose correct answers."""
    wins: list[str] = []
    losses: list[str] = []
    searches = 0
    for a, b in zip(before, after, strict=True):
        if a["id"] != b["id"] or a["trace"][0]["documents"] != b["trace"][0]["documents"]:
            raise ValueError("different questions or initial search results")
        searches += len(b["trace"]) - len(a["trace"])
        if (a["grade"] == "correct") != (b["grade"] == "correct"):
            (wins if b["grade"] == "correct" else losses).append(a["id"])
    return dict(wins=wins, losses=losses, delta_mean_searches=searches / len(before))


def review_rows(path: Path, expected: dict[str, Json]) -> dict[str, bool]:
    """Require exactly one decision per distinct answer with the original question and reference."""
    decisions: dict[str, bool] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if not isinstance(row, dict) or type(row.get("correct")) is not bool:
            raise ValueError("review needs a boolean correct field")
        correct = row.pop("correct")
        digest = key(row)
        if digest not in expected or digest in decisions:
            raise ValueError("unexpected or repeated review")
        decisions[digest] = correct
    if decisions.keys() != expected.keys():
        raise ValueError("incomplete review")
    return decisions


def report(
    root: Path,
    items: list[Json],
    names: list[str],
    *,
    baseline: str | None = None,
    blind: Path | None = None,
    reviewed: Path | None = None,
    by_round: bool = False,
) -> Json:
    protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    if protocol["questions"] != key(items) or len(set(names)) != len(names):
        raise ValueError("mismatched questions or repeated arm")
    result: Json = {}
    gold: dict[str, str] = {}
    runs: dict[str, list[Json]] = {}
    limits: dict[str, int] = {}
    unique: dict[str, Json] = {}
    if baseline is not None and (baseline not in names or len(names) < 2):
        raise ValueError("include the baseline and at least one other run")
    if blind and reviewed:
        raise ValueError("choose either a blank or a completed review")
    for name in names:
        path = root / "runs" / name
        if path.resolve().parent != (root / "runs").resolve():
            raise ValueError("invalid arm directory")
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        limits[name] = config.get("answer_at", protocol["rounds"])
        if config["policy"] == "reference":
            raise ValueError("reference is not a search arm")
        rows = []
        for item in items:
            uid = item["id"]
            r = json.loads((path / (uid + ".json")).read_text(encoding="utf-8"))
            if (
                uid != r["id"]
                or not 1 <= len(r["trace"]) <= limits[name]
                or ("answer_at" in config and len(r["trace"]) != limits[name])
            ):
                raise ValueError("mismatched run")
            grade_file = path / (uid + ".grade.json")
            if grade_file.exists():
                grade = json.loads(grade_file.read_text(encoding="utf-8"))
                if (
                    grade["answer"] != key(r["answer"])
                    or gold.setdefault(uid, grade["reference"]) != grade["reference"]
                ):
                    raise ValueError("mismatched answer or reference")
                r["grade"] = grade["grade"]
                if r["grade"] not in ("correct", "partial", "wrong", "review"):
                    raise ValueError("unknown grade")
                if blind or reviewed:
                    entry = dict(id=uid, question=item["question"], reference_sha256=gold[uid], answer=r["answer"])
                    r["review_key"] = key(entry)
                    unique[r["review_key"]] = entry
            elif baseline or blind or reviewed:
                raise ValueError("comparison or review requires complete grades")
            rows.append(r | {k: item.get(k, "unknown") for k in ("domain", "type")})
        runs[name] = rows
    if blind:
        with blind.open("x", encoding="utf-8") as f:
            for digest in sorted(unique):
                print(json.dumps(unique[digest] | {"correct": None}, ensure_ascii=False), file=f)
    if reviewed:
        decisions = review_rows(reviewed, unique)
        for rows in runs.values():
            for r in rows:
                r["grade"] = "correct" if decisions[r["review_key"]] else "not_correct"
    for name, rows in runs.items():
        stats = tally(rows, limits[name])
        if stats.get("graded", len(items)) != len(items):
            raise ValueError("incomplete grades")
        result[name] = {"all": stats}
        if by_round:
            result[name]["by_round"] = trajectory(rows, limits[name])
        if reviewed:
            result[name]["reviewed"] = True
        if baseline and name != baseline:
            result[name]["paired"] = dict(baseline=baseline, **paired(runs[baseline], rows))
        for field in ("domain", "type"):
            result[name][field] = {
                label: tally([r for r in rows if r[field] == label], limits[name])
                for label in sorted({r[field] for r in rows})
            }
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--questions", type=Path, required=True)
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--runs", nargs="+", required=True, help="completed arm names")
    p.add_argument("--baseline", help="compare each other graded run to this member of --runs")
    p.add_argument("--by-round", action="store_true", help="show evidence and sufficiency for matched search paths")
    review = p.add_mutually_exclusive_group()
    review.add_argument("--blind", type=Path, help="write a new private JSONL of distinct answers to review")
    review.add_argument("--reviewed", type=Path, help="score with a completed blind review, preserving API grades")
    a = p.parse_args()
    result = report(
        a.directory,
        questions(a.questions),
        a.runs,
        baseline=a.baseline,
        blind=a.blind,
        reviewed=a.reviewed,
        by_round=a.by_round,
    )
    if not a.blind:
        print(json.dumps(result, indent=2, ensure_ascii=False))
