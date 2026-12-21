"""Compare final, blinded judgments on two complete runs of the same questions.

The caller must supply one independent unit per ID. Scores refer to the entire
question set, including abstentions. Missing reviews are errors.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from .research import questions
from .research.journal import Json, key
from .score import binomial_cdf, upper


def _bound(events: int, n: int, alpha: float) -> float:
    result = upper(events, n, alpha)
    if result is None:
        raise ValueError("empty comparison")
    return result


def difference(wins: int, losses: int, n: int) -> Json:
    """Difference of paired proportions, candidate minus baseline.

    Test sign symmetry conditional on discordance. Bound each discordant
    probability separately with exact binomial limits and a union bound.
    This is conservative, including when there are no discordant pairs.
    """
    if any(type(v) is not int or v < 0 for v in (wins, losses, n)) or not 0 < n or wins + losses > n:
        raise ValueError("invalid paired counts")

    def high(a: int, b: int, tail: float) -> float:
        # Upper limit on P(a) minus lower limit on P(b).
        return _bound(a, n, tail / 2) - (1 - _bound(n - b, n, tail / 2))

    p = 2 * binomial_cdf(min(wins, losses), wins + losses, 0.5) if wins + losses else 1.0
    return {
        "wins": wins,
        "losses": losses,
        "ties": n - wins - losses,
        "delta": (wins - losses) / n,
        "p_two_sided": min(1.0, p),
        "ci95": [-high(losses, wins, 0.025), high(wins, losses, 0.025)],
        "lower95": -high(losses, wins, 0.05),
        "upper95": high(wins, losses, 0.05),
    }


def _check(row: Json) -> None:
    if not isinstance(row, dict) or any(type(row.get(k)) is not bool for k in ("answered", "correct", "supported")):
        raise ValueError("expected resolved boolean judgments")
    if not row["answered"] and (row["correct"] or row["supported"]):
        raise ValueError("an abstention cannot receive credit")
    if type(row.get("rounds")) is not int or not 1 <= row["rounds"] <= 3:
        raise ValueError("expected one to three searches")
    if type(row.get("delegated")) is not int or not 0 <= row["delegated"] <= row["rounds"]:
        raise ValueError("invalid delegation count")
    for k in ("usd", "seconds"):
        if type(row.get(k)) not in (int, float) or not math.isfinite(row[k]) or row[k] < 0:
            raise ValueError("invalid cost or duration")


def _outcomes(row: Json) -> dict[str, bool]:
    wrong = row["answered"] and not row["correct"]
    return {
        "complete": row["correct"] and row["supported"],
        "correct": row["correct"],
        "answered": row["answered"],
        "wrong": wrong,
        "early_wrong": wrong and row["rounds"] < 3,
    }


def summarize(items: list[Json], records: list[Json]) -> Json:
    """Require the frozen question order, one cluster per question and paired initial evidence."""
    if not items or len(items) != len(records) or len({q["id"] for q in items}) != len(items):
        raise ValueError("expected complete, unique question pairs")
    clusters: set[str] = set()
    arms = ("baseline", "candidate")
    for item, rec in zip(items, records, strict=True):
        if not isinstance(rec, dict) or rec.get("id") != item["id"] or rec.get("question_hash") != key(item):
            raise ValueError("different questions or order")
        cluster = rec.get("cluster")
        if not isinstance(cluster, str) or not cluster.strip() or cluster.strip().casefold() in clusters:
            raise ValueError("analysis requires unique independent clusters")
        clusters.add(cluster.strip().casefold())
        for arm in arms:
            _check(rec.get(arm, {}))
        initial = rec["baseline"].get("initial")
        if not isinstance(initial, str) or not initial.strip() or initial != rec["candidate"].get("initial"):
            raise ValueError("initial search results differ or are missing")

    n = len(records)
    totals = {}
    for arm in arms:
        rows = [rec[arm] for rec in records]
        outcomes = [_outcomes(row) for row in rows]
        counts = {k: sum(result[k] for result in outcomes) for k in outcomes[0]}
        totals[arm] = {
            **counts,
            "accuracy_when_answered": counts["correct"] / counts["answered"] if counts["answered"] else None,
            "searches": sum(r["rounds"] for r in rows),
            "delegations": sum(r["delegated"] for r in rows),
            "usd": math.fsum(r["usd"] for r in rows),
            "p95_seconds": sorted(r["seconds"] for r in rows)[math.ceil(0.95 * n) - 1],
        }
    pairs = [(_outcomes(rec["baseline"]), _outcomes(rec["candidate"])) for rec in records]
    comparisons = {}
    for name in pairs[0][0]:
        # For errors a win is an additional error, so a positive delta is worse.
        gains = sum(b[name] and not a[name] for a, b in pairs)
        losses = sum(a[name] and not b[name] for a, b in pairs)
        comparisons[name] = difference(gains, losses, n)
    return dict(n=n, questions=key(items), records=key(records), totals=totals, comparisons=comparisons)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--judgments", type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.judgments.read_text(encoding="utf-8").splitlines()]
    print(json.dumps(summarize(questions(args.questions), rows), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
