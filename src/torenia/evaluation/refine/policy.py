"""Opt-in two-pass selection and bounded search. Probabilities do not certify original sources."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Literal
from urllib.parse import urlsplit

from ..predict import ask
from ..research.journal import Json, key
from ..research.loop import Torenia, record, reserve, state
from ..research.provider import call
from ..research.verified import calibrate, draft, required_host, split

EXPLICIT = (
    "提示された根拠だけを使い、質問にある対象・時点・出典の指定と、すべての質問項目を一つずつ確認してください。"
    "比較では両方の値と結論、連鎖した質問では途中の事実と最後の答えが必要です。"
    "どれか一つでも資料にないか、未解決の矛盾があれば「いいえ」。すべてを裏付けられるときだけ「はい」。"
)


def log_odds(p: float) -> float:
    if type(p) not in (float, int) or not 0 <= p <= 1:
        raise ValueError("invalid probability")
    p = max(1e-9, min(1 - 1e-9, p))
    return math.log(p / (1 - p))


@dataclass(frozen=True)
class Gate:
    """Threshold is in final probability space, independent of the old raw threshold."""

    temperature: float
    threshold: float
    slope: float = 1
    bias: float = 0
    explicit: bool = False
    bidirectional: bool = True
    review_below: float = 0.70

    def __post_init__(self) -> None:
        if (
            not all(
                math.isfinite(x) for x in (self.temperature, self.threshold, self.slope, self.bias, self.review_below)
            )
            or self.temperature <= 0
            or self.slope < 0
            or not 0 < self.threshold < 1
            or not 0 <= self.review_below <= 1
        ):
            raise ValueError("invalid gate settings")

    def probability(self, raw: list[float]) -> float:
        if not raw or len(raw) > 2:
            raise ValueError("expected one or two scores")
        mean = math.fsum(calibrate(log_odds(x), self.temperature, self.temperature) for x in raw) / len(raw)
        return calibrate(self.slope * log_odds(mean) + self.bias, 1, 1)

    def route(self, raw: list[float], *, missing: bool) -> Json:
        p = self.probability(raw)
        stop = p >= self.threshold
        disagree = len({self.probability([x]) >= self.threshold for x in raw}) > 1
        # A second opinion can veto a stop. It cannot turn a low score into an early answer.
        return dict(
            p=p, provisional=stop, delegated=stop and (disagree or missing or p < self.review_below), disagree=disagree
        )


def score(selector: Torenia, q: str, docs: list[Json], gate: Gate) -> float:
    if not gate.explicit:
        return selector.predict(q, docs, False)[1]
    req = record(q, docs, False)
    req["input"]["instructions"] = EXPLICIT
    p = selector.journal.invoke(
        "torenia", {"model": selector.gguf, **req}, lambda: {"scores": ask(selector.server, req)}
    )["scores"]
    if type(p) not in (float, int) or not 0 <= p <= 1:
        raise ValueError("invalid sufficiency response")
    return float(p)


def select(selector: Torenia, q: str, pool: list[Json], parts: list[str], gate: Gate) -> Json:
    if not pool:
        raise ValueError("empty evidence")
    rows = [selector.predict(q, [doc], True) for doc in pool]
    values = [math.fsum(i * p for i, p in enumerate(row)) for row in rows]
    matrix = [[selector.predict(part, [doc], False, subquery=True)[1] for doc in pool] for part in parts]
    missing = [part for part, row in zip(parts, matrix, strict=True) if max(row) < 0.5]
    # Keep acquisition order after selecting the set. Only the scorer reverses, never the citation indices.
    keep = sorted(reserve(values, matrix))
    selected = [pool[i] for i in keep]
    raw = [score(selector, q, selected, gate)]
    if gate.bidirectional and len(selected) > 1:
        raw.append(score(selector, q, selected[::-1], gate))
    route = gate.route(raw, missing=bool(missing))
    reply = None
    if route["delegated"]:
        reply = call(
            selector.journal,
            "delegate",
            state(q, selected),
            prompt="提示資料だけで全要件の対象、時点、単位、出典を照合。比較では両方の値、連鎖では途中の事実も必要。すべて確認できるときだけtrue。",
            schema={"sufficient": {"type": "boolean"}},
        ).get("sufficient")
    stop = route["provisional"] and (not route["delegated"] or reply is True)
    return dict(
        **route,
        stop=stop,
        reply=reply,
        raw=raw,
        selected=selected,
        keep=[i + 1 for i in keep],
        values=values,
        probabilities=rows,
        requirements=parts,
        missing=missing,
        requirement_scores=matrix,
    )


def allow_next(completed: int, missing: list[str], third: Literal["always", "never", "missing"]) -> bool:
    """Make the third-round choice explicit for comparisons and prefix replay."""
    if third not in ("always", "never", "missing") or not 0 <= completed <= 3:
        raise ValueError("invalid round policy")
    return completed < 2 or (completed == 2 and (third == "always" or (third == "missing" and bool(missing))))


def attributed(claims: list[Json], selected: list[Json]) -> list[Json]:
    return [dict(text=c["text"], sources=[selected[i - 1] for i in c["citations"]]) for c in claims]


def _query(term: str, host: str | None) -> str:
    if not term.strip():
        raise ValueError("empty search")
    if host and f"site:{host}" not in term.split():
        term = f"site:{host} {term}"
    if len(term) > 500:
        raise ValueError("long search")
    return term


def eligible(doc: Json, host: str | None) -> bool:
    """Never split mixed attribution into a claim about one of its sources."""
    return bool(doc["urls"]) and (
        host is None or (doc["source"] == host and all(urlsplit(u).hostname == host for u in doc["urls"]))
    )


def run(
    selector: Torenia,
    question: str,
    gate: Gate,
    *,
    third: Literal["always", "never", "missing"],
    check_originals: Callable[[str, list[Json]], Json] | None = None,
) -> Json:
    """Bounded search with an explicit budget policy. Optionally require review of the cited originals."""
    if third not in ("always", "never", "missing") or not question.strip():
        raise ValueError("invalid search request")
    journal = selector.journal
    start = len(journal.trace)
    parts = split(journal, question)
    pool: list[Json] = []
    trace: list[Json] = []
    host = required_host(question)
    query = _query(question, host)
    reason = "budget"
    for n in range(3):
        if trace:
            prev = trace[-1]
            req = dict(
                **state(question, prev["selected"]),
                past_queries=[s["query"] for s in trace],
                missing_requirements=prev["missing"],
                required_host=host,
            )
            if not allow_next(n, prev["missing"], third):
                break
            if n == 2 and third == "missing":
                req["instruction"] = "未確認の項目を明示し、未使用の資料を狙って検索する。"
            term = call(journal, "plan", req)["query"].strip()
            term = _query(term, host)
            if any("".join(term.casefold().split()) == "".join(s["query"].casefold().split()) for s in trace):
                reason = "duplicate_query"
                break
            query = term
        web = call(journal, "search", {"query": query}, attributed=True)
        for doc in web["documents"]:
            doc["id"] = key([doc["urls"], doc["text"]])
            if eligible(doc, host) and not any(d["id"] == doc["id"] for d in pool):
                pool.append(doc)
        step: Json = (
            select(selector, question, pool, parts, gate)
            if pool
            else dict(stop=False, keep=[], selected=[], missing=parts, delegated=False)
        )
        candidate = draft(journal, question, step["selected"], keyed=True) if step["stop"] else {}
        accepted = candidate.get("accepted") is True
        if accepted and check_originals is not None:
            check = check_originals(question, attributed(candidate["claims"], step["selected"]))
            candidate = dict(candidate, originals=check, card_accepted=True, accepted=check.get("accepted") is True)
            accepted = candidate["accepted"]
        trace.append(
            dict(
                **web,
                **step,
                query=query,
                candidate=candidate,
                action="answer" if accepted else "continue",
                calls=journal.trace[start:],
            )
        )
        start = len(journal.trace)
        if accepted:
            reason = "verified_cards" if check_originals is None else "verified_originals"
            break
    final = trace[-1]
    if reason not in ("verified_cards", "verified_originals"):
        final["action"] = "abstain"
    claims = final["candidate"]["claims"] if final["action"] == "answer" else []
    return dict(
        trace=trace,
        rounds=len(trace),
        decision=final["action"],
        reason=reason,
        gate=asdict(gate),
        third=third,
        answer="".join(c["text"] for c in claims),
        claims=attributed(claims, final["selected"]),
        calls=[k for t in trace for k in t["calls"]] + journal.trace[start:],
    )
