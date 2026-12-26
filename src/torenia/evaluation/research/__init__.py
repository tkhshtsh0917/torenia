"""Compare search decisions on public questions with a live web API or replay their saved calls.

Use a separate run name for each policy. All runs in a directory share the same questions,
search cache and cost ledger. Offline replay is the default. Live calls use OPENAI_API_KEY.
Only submit public questions. Keep the directory private.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from functools import partial
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

from .journal import MODEL, Journal, Json, key, pinned
from .loop import LEVELS, POLICIES, RANK, STOP, Torenia, answer, judge, run, strategy
from .provider import PROMPTS, SAFETY, SCHEMAS, call
from .rounds import evidence, prefixes


def questions(path: Path) -> list[Json]:
    items = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    seen = set()
    for item in items:
        if (
            not isinstance(item, dict)
            or set(item) - {"id", "question", "domain", "type"}
            or not all(isinstance(v, str) and v.strip() for v in item.values())
            or not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", item.get("id", ""))
            or item["id"].casefold() == "config"
            or item["id"].casefold() in seen
            or not 0 < len(item.get("question", "")) <= 400
        ):
            raise ValueError("expected unique IDs and short public questions only")
        seen.add(item["id"].casefold())
    if not items:
        raise ValueError("no questions")
    return items


def model(server: str, gguf: Path) -> str:
    parsed = urlsplit(server)
    if (
        parsed.scheme != "http"
        or parsed.hostname not in ("127.0.0.1", "localhost", "::1")
        or parsed.username
        or parsed.path.rstrip("/")
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("expected a local llama-server URL")
    with urlopen(server.rstrip("/") + "/props", timeout=20) as r:
        props = json.load(r)
    path = Path(props["model_path"])
    if not path.samefile(gguf):
        raise ValueError("server model does not match --gguf")
    with gguf.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--questions", type=Path, required=True, help="public JSONL with id and question")
    p.add_argument("--directory", required=True, type=Path, help="private journal and output directory")
    p.add_argument("--run", required=True, help="arm name, e.g. baseline or candidate")
    p.add_argument("--policy", choices=("torenia", "reader", "reference"), default="torenia")
    # Before --pair-percent, argparse accepted --p as an abbreviation of --policy.
    p.add_argument("--p", dest="policy", choices=("torenia", "reader", "reference"), help=argparse.SUPPRESS)
    p.add_argument("--rounds", type=int, choices=range(1, 7), default=3)
    p.add_argument("--threshold", type=float, help="raw stop logit fixed on development data")
    p.add_argument(
        "--coverage",
        choices=POLICIES,
        help="reserve evidence per independent requirement, optionally seek missing facts",
    )
    p.add_argument("--from-run", help="replay a recorded torenia run for --answer-at")
    p.add_argument("--answer-at", type=int, help="answer using only the evidence kept at this one-based round")
    p.add_argument("--server", default="http://127.0.0.1:8080")
    p.add_argument("--gguf", type=Path, help="GGUF loaded by the local server, checked in live mode")
    p.add_argument("--live", action="store_true", help="allow paid calls and local inference on cache misses")
    p.add_argument(
        "--budget-usd", type=float, help="maximum estimated API cost for this directory, including previous calls"
    )
    p.add_argument(
        "--pair-percent",
        type=int,
        help="save a stable 1–100 percent sample of initial states for offline paired evaluation",
    )
    p.add_argument("--limit", type=int, help="run the first N questions, e.g. for a pilot")
    p.add_argument("--references", type=Path, help="grade against a separate JSONL of id, answer entries")
    return p


def main() -> None:
    args = parser().parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", args.run):
        raise ValueError("invalid run name")
    if args.live and (not args.budget_usd or not math.isfinite(args.budget_usd) or args.budget_usd <= 0):
        raise ValueError("live mode requires a positive --budget-usd")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive")
    items = questions(args.questions)
    refs = {}
    if args.references:
        records = [json.loads(line) for line in args.references.read_text(encoding="utf-8").splitlines()]
        refs = {row["id"]: row["answer"] for row in records}
        if (
            args.policy == "reference"
            or set(refs) != {r["id"] for r in items}
            or len(refs) != len(records)
            or not all(isinstance(v, str) and v.strip() for v in refs.values())
        ):
            raise ValueError("expected one reviewed reference per ID")
    root = args.directory
    out = root / "runs" / args.run
    if (args.from_run is None) != (args.answer_at is None):
        raise ValueError("use --from-run and --answer-at together")
    derived = args.from_run is not None
    if args.pair_percent is not None and (not 1 <= args.pair_percent <= 100 or derived or args.policy != "torenia"):
        raise ValueError("--pair-percent needs an original Torenia run and 1–100")
    if args.coverage and (derived or args.policy != "torenia"):
        raise ValueError("coverage requires an original torenia run")
    protocol = {
        "questions": key(items),
        "version": 1,
        "model": MODEL,
        "rounds": args.rounds,
        "prompts": key([SAFETY, PROMPTS, SCHEMAS, STOP, RANK, LEVELS]),
    }
    if args.live and not derived:
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
    pinned(root / "protocol.json", protocol, replay=derived or not args.live)
    digest = None
    if derived:
        if (
            args.policy != "torenia"
            or args.threshold is not None
            or args.gguf
            or args.from_run.casefold() == args.run.casefold()
        ):
            raise ValueError("use a new run name and inherit the source model and threshold")
        config, paths = prefixes(root, args.from_run, items[: args.limit], args.rounds, args.answer_at)
    elif args.policy == "torenia":
        if args.threshold is None or not math.isfinite(args.threshold):
            raise ValueError("torenia requires a finite stop logit")
        if args.live:
            if not args.gguf:
                raise ValueError("use --gguf in live mode")
            digest = model(args.server, args.gguf)
        else:
            digest = json.loads((out / "config.json").read_text())["gguf"]
    elif args.threshold is not None or args.gguf:
        raise ValueError("threshold and GGUF only apply to torenia")
    if args.live:
        out.mkdir(parents=True, exist_ok=True, mode=0o700)
    if not derived:
        config = dict(policy=args.policy, threshold=args.threshold, gguf=digest)
        if args.coverage:
            config.update(strategy(args.coverage))
    pinned(out / "config.json", config, replay=not args.live)
    journal = Journal(root / "calls.sqlite3", live=args.live, budget=args.budget_usd or 0)
    select = (
        Torenia(journal, args.server, digest, float(args.threshold), args.coverage)
        if digest and args.threshold is not None
        else None
    )
    try:
        for i, item in enumerate(items[: args.limit], 1):
            uid = item["id"]
            q = item["question"]
            journal.trace.clear()
            observer = None
            if derived:
                steps = paths[uid]
                journal.trace.extend(k for step in steps for k in step["calls"])
                result = answer(q, steps, evidence(steps), journal)
            elif args.policy == "reference":
                result = call(journal, "reference", {"question": q})
            else:
                if args.pair_percent is not None:
                    from .pairs import capture

                    observer = partial(
                        capture,
                        root / "pairs" / args.run,
                        args.pair_percent,
                        dict(protocol=protocol, config=config),
                        item,
                    )
                result = run(q, args.rounds, journal, select, observe=observer if args.live else None)
            trace = result | {"id": uid, "calls": list(journal.trace)}
            pinned(out / (uid + ".json"), trace, replay=not args.live)
            if observer is not None and not args.live:
                observer(trace["trace"][0])
            if refs:
                grade = judge(journal, q, refs[uid], result["answer"])
                pinned(
                    out / (uid + ".grade.json"),
                    grade | dict(reference=key(refs[uid]), answer=key(result["answer"])),
                    replay=not args.live,
                )
            print(i, uid, len(result.get("trace", [])), f"ledger USD {journal.cost():.5f}", flush=True)
    finally:
        journal.close()
