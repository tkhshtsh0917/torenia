"""Run a balanced, paired development comparison. Offline by default."""

import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import model, questions
from .journal import MODEL, Journal, key, pinned
from .loop import Torenia, judge
from .verified import run_verified


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("directory", "questions", "references"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--server", default="http://127.0.0.1:18668")
    p.add_argument("--gguf", type=Path)
    p.add_argument("--live", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--budget", type=float, default=0)
    p.add_argument("--outside", type=float, default=0)
    p.add_argument("--threshold", type=float, required=True)
    p.add_argument("--temperature", type=float, default=1)
    p.add_argument("--negative", type=float, default=1)
    p.add_argument("--delta", type=float, default=0.7)
    p.add_argument("--force", action="store_true")
    p.add_argument("--force-first", type=int, default=0)
    a = p.parse_args()
    if (
        not math.isfinite(a.threshold)
        or not 0.5 <= a.delta < 1
        or not all(math.isfinite(x) and x > 0 for x in (a.temperature, a.negative))
    ):
        raise ValueError("invalid calibration")
    root = a.directory
    items = questions(a.questions)
    refs = [json.loads(line) for line in a.references.read_text().splitlines()]
    ref = {r["id"]: r["answer"] for r in refs}
    if len(refs) != len(items) or set(ref) != {x["id"] for x in items}:
        raise ValueError("reference mismatch")
    if a.live:
        if not a.gguf or not 0 <= a.outside < a.budget or not math.isfinite(a.budget):
            raise ValueError("missing model or budget")
        digest = model(a.server, a.gguf)
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
    else:
        digest = json.loads((root / "protocol.json").read_text())["gguf"]
    policies = ["rank", "retain", "redirect"]
    settings = dict(t=a.temperature, negative=a.negative, delta=a.delta)
    code = key([f.read_text() for f in sorted(Path(__file__).parent.glob("*.py"))])
    pinned(
        root / "protocol.json",
        dict(
            version=2,
            questions=key(items),
            refs=key(refs),
            gguf=digest,
            code=code,
            provider=MODEL,
            threshold=a.threshold,
            policies=policies,
            **settings,
        ),
        replay=not a.live,
    )
    for policy in policies:
        if a.live:
            (root / policy).mkdir(exist_ok=True)

    def one(pair: tuple[int, dict[str, str]]) -> None:
        for attempt in range(3):
            try:
                execute(pair)
                return
            except (OSError, RuntimeError, ValueError) as e:
                retryable = (
                    isinstance(e, (TimeoutError, ConnectionError))
                    or "API error 50" in str(e)
                    or str(e).startswith("incomplete ")
                )
                if not a.live or not retryable or attempt == 2:
                    raise
                time.sleep(2**attempt)

    def execute(pair: tuple[int, dict[str, str]]) -> None:
        i, item = pair
        uid = item["id"]
        q = item["question"]
        j = Journal(root / "calls.sqlite3", live=a.live, budget=a.budget - a.outside)
        try:
            selector = Torenia(j, a.server, digest, a.threshold)
            for k in range(len(policies)):
                arm = policies[(i + k) % len(policies)]
                j.trace.clear()
                result = run_verified(selector, q, policy=arm, force=a.force or i < a.force_first, **settings)
                file = root / arm / (uid + ".json")
                natural = result | dict(trace=result["trace"][: result["rounds"]], id=uid)
                pinned(file, natural, replay=not a.live)
                if a.force or i < a.force_first:
                    pinned(root / arm / (uid + ".forced.json"), result, replay=not a.live)
                grade = judge(j, q, ref[uid], result["answer"]) if result["answer"] else {"grade": "abstain"}
                pinned(root / arm / (uid + ".grade.json"), grade, replay=not a.live)
            print(i, uid, round(j.cost(), 5), flush=True)
        finally:
            j.close()

    with ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(one, enumerate(items[: a.limit])))


if __name__ == "__main__":
    main()
