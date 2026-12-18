"""Summarize completed research arms on the same questions. Never read a partial arm as complete."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from . import questions
from .journal import Json, key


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


def report(root: Path, items: list[Json], names: list[str]) -> Json:
    protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    if protocol["questions"] != key(items) or len(set(names)) != len(names):
        raise ValueError("mismatched questions or repeated arm")
    result: Json = {}
    gold: dict[str, str] = {}
    for name in names:
        path = root / "runs" / name
        if path.resolve().parent != (root / "runs").resolve():
            raise ValueError("invalid arm directory")
        if json.loads((path / "config.json").read_text(encoding="utf-8"))["policy"] == "reference":
            raise ValueError("reference is not a search arm")
        rows = []
        for item in items:
            uid = item["id"]
            r = json.loads((path / (uid + ".json")).read_text(encoding="utf-8"))
            if uid != r["id"] or not 1 <= len(r["trace"]) <= protocol["rounds"]:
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
            rows.append(r | {k: item.get(k, "unknown") for k in ("domain", "type")})
        stats = tally(rows, protocol["rounds"])
        if stats.get("graded", len(items)) != len(items):
            raise ValueError("incomplete grades")
        result[name] = {"all": stats}
        for field in ("domain", "type"):
            result[name][field] = {
                label: tally([r for r in rows if r[field] == label], protocol["rounds"])
                for label in sorted({r[field] for r in rows})
            }
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--questions", type=Path, required=True)
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--runs", nargs="+", required=True, help="completed arm names")
    a = p.parse_args()
    print(json.dumps(report(a.directory, questions(a.questions), a.runs), indent=2, ensure_ascii=False))
