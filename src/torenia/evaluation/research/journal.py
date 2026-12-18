"""Content-addressed calls, shared across arms. A cache miss in replay never makes a request."""

from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import time
from collections.abc import Callable
from pathlib import Path
from threading import Lock
from typing import Any
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener

Json = dict[str, Any]
MODEL = "gpt-5.4-mini-2026-03-17"
ENDPOINT = "https://api.openai.com/v1/responses"


def compact(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def key(data: Any) -> str:
    return hashlib.sha256(compact(data).encode()).hexdigest()


def pinned(path: Path, data: Json, *, replay: bool) -> None:
    if replay or path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != data:
            raise ValueError(f"mismatch at {path}, choose a new run directory")
    else:
        with path.open("x", encoding="utf-8") as f:
            f.write(compact(data) + "\n")


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


def responses(body: Json) -> Json:
    """Only the provider receives the bearer token. Never include it in a trace or an exception."""
    token = os.environ.get("OPENAI_API_KEY")
    if not token:
        raise ValueError("set OPENAI_API_KEY for live runs")
    req = Request(
        ENDPOINT,
        data=compact(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + token},
    )
    try:
        with build_opener(NoRedirect()).open(req, timeout=120) as response:
            return json.load(response)
    except HTTPError as exc:
        raise RuntimeError(f"Responses API error {exc.code}, inspect the project and limits before retrying") from None


_locks = [Lock() for _ in range(256)]


class Journal:
    """One SQLite file per comparison. Account for an interrupted request before attempting the next."""

    def __init__(self, path: Path, *, live: bool, budget: float = 0) -> None:
        if live and not (math.isfinite(budget) and budget > 0):
            raise ValueError("give a positive finite budget in USD")
        self.live = live
        self.budget = budget
        self.db = sqlite3.connect(path.resolve().as_uri() + ("?mode=rwc" if live else "?mode=ro"), uri=True)
        if live:
            self.db.execute("""CREATE TABLE IF NOT EXISTS calls
                (k TEXT PRIMARY KEY, role TEXT, result TEXT, checksum TEXT, seconds REAL, created REAL)""")
            self.db.execute("CREATE TABLE IF NOT EXISTS costs (k TEXT, usd REAL, pending INTEGER)")
        self.trace: list[str] = []

    def close(self) -> None:
        self.db.close()

    def cost(self) -> float:
        return float(self.db.execute("SELECT coalesce(sum(usd),0) FROM costs").fetchone()[0])

    def invoke(self, role: str, payload: Json, generate: Callable[[], Json], *, paid: bool = False) -> Json:
        signature = key([role, payload])
        with _locks[int(signature[:2], 16)]:
            return self._invoke(signature, role, payload, generate, paid)

    def _invoke(self, signature: str, role: str, payload: Json, generate: Callable[[], Json], paid: bool) -> Json:
        self.trace.append(signature)
        with self.db as db:
            if self.live:
                db.execute("BEGIN IMMEDIATE")
            stored = db.execute("SELECT result, checksum FROM calls WHERE k=?", (signature,)).fetchone()
            if stored:
                result = json.loads(stored[0])
                if key(result) != stored[1]:
                    raise ValueError("damaged call in journal")
                return result
            if not self.live:
                raise ValueError(f"missing {role} call in offline replay")
            if paid:
                if (
                    payload["model"] != MODEL
                    or payload["max_output_tokens"] > 1600
                    or payload.get("max_tool_calls", 0) > 3
                ):
                    raise ValueError("unsupported tariff")
                if not os.getenv("OPENAI_API_KEY"):
                    raise ValueError("set OPENAI_API_KEY for live runs")
                # 400k context, <=1600 output tokens and <=3 searches. Keep failed reservations charged.
                reserve = 0.35
                if self.cost() + reserve > self.budget:
                    raise ValueError("budget reached before the next request")
                reservation = db.execute("INSERT INTO costs VALUES(?,?,1)", (signature, reserve)).lastrowid
        start = time.monotonic()
        result = generate()
        elapsed = time.monotonic() - start
        with self.db as db:
            if paid and not (role == "delegate" and result.get("failed_delegate")):
                usage = result["usage"]
                hits = sum(x["type"] == "web_search_call" for x in result["output"])
                usd = (usage["input_tokens"] * 0.75 + usage["output_tokens"] * 4.50) / 1e6 + hits * 0.01
                if result["model"] != MODEL or not 0 <= usd <= reserve:
                    raise ValueError("unexpected model or token use")
                db.execute("UPDATE costs SET usd=?, pending=0 WHERE rowid=?", (usd, reservation))
            db.execute(
                "INSERT INTO calls VALUES (?,?,?,?,?,?)",
                (signature, role, compact(result), key(result), elapsed, time.time()),
            )
        return result

    def durations(self, ids: list[str]) -> float:
        return sum(self.db.execute("SELECT seconds FROM calls WHERE k=?", (k,)).fetchone()[0] for k in ids)
