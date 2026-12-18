"""Compare evidence and sufficiency over time on the same set of questions."""

from __future__ import annotations

import json
import re
from pathlib import Path
from statistics import mean

from .journal import Journal, Json, pinned
from .loop import Torenia, check_ids, extend, run, strategy


def evidence(trace: list[Json]) -> list[Json]:
    pool: list[Json] = []
    seen: set[tuple[str, str, str]] = set()
    for step in trace:
        extend(pool, seen, step["documents"])
    keep = trace[-1]["keep"]
    check_ids(keep, len(pool))
    return [pool[i - 1] for i in keep]


def prefixes(root: Path, source: str, items: list[Json], limit: int, at: int) -> tuple[Json, dict[str, list[Json]]]:
    """Verify the entire source before any new paid answer. Never extend a stopped path."""
    folder = root / "runs" / source
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", source) or folder.resolve().parent != (root / "runs").resolve():
        raise ValueError("invalid source run")
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    if config["policy"] != "torenia" or "answer_at" in config or not 1 <= at <= limit:
        raise ValueError("expected an original torenia run and a valid round")
    paths = {}
    replay = Journal(root / "calls.sqlite3", live=False)
    try:
        coverage = config.get("coverage")
        if coverage and strategy(coverage)["coverage_version"] != config.get("coverage_version"):
            raise ValueError("coverage version mismatch")
        select = Torenia(replay, "", config["gguf"], config["threshold"], coverage)
        for item in items:
            uid = item["id"]
            replay.trace.clear()
            result = run(item["question"], limit, replay, select)
            pinned(folder / f"{uid}.json", result | {"id": uid, "calls": replay.trace}, replay=True)
            if len(result["trace"]) < at:
                raise ValueError(f"{uid} stopped before round {at}")
            paths[uid] = result["trace"][:at]
    finally:
        replay.close()
    return config | {"from_run": source, "answer_at": at}, paths


def trajectory(rows: list[Json], limit: int) -> Json:
    """Separate all-path counts from a fixed cohort with scores at every step."""
    series: list[list[tuple[int, int, int, float | None]]] = []
    for row in rows:
        pool: list[Json] = []
        seen: set[tuple[str, str, str]] = set()
        path = []
        for step in row["trace"]:
            old = len(pool)
            extend(pool, seen, step["documents"])
            check_ids(step["keep"], len(pool))
            score = step.get("p")
            if score is not None and (not pool or not 0 <= score <= 1):
                raise ValueError("invalid sufficiency score")
            path.append((len(pool), len({d["url"] for d in pool}), sum(i > old for i in step["keep"]), score))
        series.append(path)
    complete = [s for s in series if len(s) == limit]
    scored = [[float(x[3]) for x in s if x[3] is not None] for s in complete]
    matched = [ps for ps in scored if len(ps) == limit]
    steps = []
    for i in range(limit):
        point: Json = {"round": i + 1, "reached": sum(len(s) > i for s in series)}
        if complete:
            point.update(
                mean_candidates=mean(s[i][0] for s in complete),
                mean_distinct_urls=mean(s[i][1] for s in complete),
                mean_new_selected=mean(s[i][2] for s in complete),
            )
        if matched:
            point["mean_sufficiency"] = mean(ps[i] for ps in matched)
            if i:
                point.update(
                    increased=sum(ps[i] > ps[i - 1] for ps in matched),
                    decreased=sum(ps[i] < ps[i - 1] for ps in matched),
                    unchanged=sum(ps[i] == ps[i - 1] for ps in matched),
                )
        steps.append(point)
    return dict(complete=len(complete), scored=len(matched), steps=steps)
