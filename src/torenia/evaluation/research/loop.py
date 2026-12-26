"""A bounded web search loop. Send the reader only what survives selection."""

from __future__ import annotations

import math
from collections.abc import Callable

from ..predict import ask
from .journal import Journal, Json, key
from .provider import SPLIT, SPLIT_FIELDS, call

STOP = "提示された根拠全体から、質問の全項目に矛盾なく回答できるか。"
RANK = "この一件だけで質問に答えられる度合いを選ぶ。"
SUBQUERY = "この一件だけで指定された個別の問いに答えられるか。"
POLICIES = ("retain", "focus", "uncertain")
MIN_COVERAGE = 0.5
UNCERTAIN_MAX_LOGIT = 0.0


def strategy(name: str) -> Json:
    if name not in POLICIES:
        raise ValueError("unknown coverage strategy")
    settings: list[object] = [1, SPLIT, SPLIT_FIELDS, SUBQUERY, MIN_COVERAGE]
    if name == "uncertain":
        settings.append(UNCERTAIN_MAX_LOGIT)
    return {"coverage": name, "coverage_version": key(settings)}


def requirements(result: Json) -> list[str]:
    parts = result["requirements"]
    if not isinstance(parts, list) or not all(isinstance(x, str) for x in parts):
        raise ValueError("invalid requirement format")
    clean = [x.strip() for x in parts]
    if not (2 <= len(clean) <= 3 and len(set(clean)) == len(clean) and all(0 < len(x) <= 400 for x in clean)):
        return []
    return clean


def reserve(values: list[float], scores: list[list[float]]) -> list[int]:
    """Keep the strongest witness per requirement, then fill and order by usefulness."""
    order = sorted(range(len(values)), key=lambda i: -values[i])
    winners = [max(order, key=row.__getitem__) for row in scores]
    chosen = set(list(dict.fromkeys(winners + order))[:3])
    return [i for i in order if i in chosen]


LEVELS = ("対象が違う", "対象は同じだが答えはない", "一部のみ答えている", "すべて答えている")


def state(question: str, docs: list[Json]) -> Json:
    return dict(
        question=question,
        evidence=[dict(number=i, source=d["source"], title=d["title"], text=d["text"]) for i, d in enumerate(docs, 1)],
    )


def record(question: str, docs: list[Json], rank: bool) -> Json:
    options: list[Json]
    if rank:
        options = [dict(label=str(i), description=t, value=i) for i, t in enumerate(LEVELS)]
    else:
        options = [dict(label="false", description="いいえ"), dict(label="true", description="はい")]
    return {
        "input": dict(
            state=state(question, docs),
            type="score" if rank else "noul",
            instructions=RANK if rank else STOP,
            options=options,
        )
    }


class Torenia:
    def __init__(self, journal: Journal, server: str, gguf: str, threshold: float, coverage: str | None = None) -> None:
        self.journal = journal
        self.server = server.rstrip("/")
        self.gguf = gguf
        self.threshold = threshold
        self.coverage = coverage

    def predict(self, question: str, docs: list[Json], rank: bool, *, subquery: bool = False) -> list[float]:
        item = record(question, docs, rank)
        if subquery:
            item["input"]["instructions"] = SUBQUERY
        result = self.journal.invoke(
            "torenia", {"model": self.gguf, **item}, lambda: {"scores": ask(self.server, item)}
        )
        p = result["scores"]
        scores = p if isinstance(p, list) else [1 - p, p]
        if len(scores) != (4 if rank else 2) or not all(0 <= x <= 1 for x in scores) or abs(sum(scores) - 1) > 1e-5:
            raise ValueError("malformed decision")
        return scores

    def __call__(self, question: str, pool: list[Json]) -> Json:
        probabilities = [self.predict(question, [doc], True) for doc in pool]
        scores = [sum(i * p for i, p in enumerate(ps)) for ps in probabilities]
        parts: list[str] = []
        if self.coverage:
            parts = requirements(call(self.journal, "split", {"question": question}))
        matrix = [[self.predict(part, [doc], False, subquery=True)[1] for doc in pool] for part in parts]
        keep = reserve(scores, matrix)
        missing = [part for part, row in zip(parts, matrix, strict=True) if max(row) < MIN_COVERAGE]
        extra: Json = {}
        if self.coverage:
            extra = dict(requirements=parts, requirement_scores=matrix, missing=missing, coverage=self.coverage)
        p = self.predict(question, [pool[i] for i in keep], False)[1]
        clipped = max(1e-9, min(1 - 1e-9, p))
        z = math.log(clipped / (1 - clipped))
        seek = bool(missing) and self.coverage == "focus"
        if self.coverage == "uncertain":
            seek = bool(missing) and self.threshold <= z < UNCERTAIN_MAX_LOGIT
            extra["seek_missing"] = seek
        return dict(
            keep=[i + 1 for i in keep],
            stop=z >= self.threshold and not seek,
            logit=z,
            p=p,
            values=scores,
            probabilities=probabilities,
            **extra,
        )


def check_ids(ids: list[int], n: int) -> None:
    if len(ids) != len(set(ids)) or any(type(i) is not int or not 1 <= i <= n for i in ids):
        raise ValueError("invalid source indices")


def extend(pool: list[Json], seen: set[tuple[str, str, str]], docs: list[Json]) -> None:
    for doc in docs:
        identity = (doc["source"], doc["title"], doc["text"])
        if identity not in seen:
            pool.append(doc)
            seen.add(identity)


def run(
    question: str,
    rounds: int,
    journal: Journal,
    select: Callable[[str, list[Json]], Json] | None,
    *,
    observe: Callable[[Json], None] | None = None,
) -> Json:
    query = question
    pool: list[Json] = []
    selected: list[Json] = []
    seen: set[tuple[str, str, str]] = set()
    trace: list[Json] = []
    for _ in range(rounds):
        start = len(journal.trace)
        if trace:
            request = dict(**state(question, selected), past_queries=[t["query"] for t in trace])
            if (trace[-1].get("coverage") == "focus" or trace[-1].get("seek_missing")) and trace[-1].get("missing"):
                request["missing_requirements"] = trace[-1]["missing"]
            plan = call(journal, "plan", request)
            query = plan["query"].strip()
            if not query or len(query) > 500:
                raise ValueError("invalid follow-up query")
        web = call(journal, "search", {"query": query})
        extend(pool, seen, web["documents"])
        if not pool:
            decision: Json = {"keep": [], "stop": False}
        elif select is None:
            decision = call(journal, "reader", state(question, pool))
        else:
            decision = select(question, pool)
        keep = decision["keep"]
        check_ids(keep, len(pool))
        if (pool and not 1 <= len(keep) <= 3) or type(decision["stop"]) is not bool:
            raise ValueError("invalid selection")
        selected = [pool[i - 1] for i in keep]
        trace.append(dict(query=query, **web, **decision, calls=journal.trace[start:]))
        if len(trace) == 1 and observe is not None:
            observe(trace[0])
        if decision["stop"]:
            break
    return answer(question, trace, selected, journal)


def answer(question: str, trace: list[Json], selected: list[Json], journal: Journal) -> Json:
    if selected:
        response = call(journal, "answer", state(question, selected))
    else:
        response = {"answer": "根拠がないため不明", "citations": []}
    check_ids(response["citations"], len(selected))
    urls = [selected[i - 1]["url"] for i in response["citations"]]
    return dict(
        trace=trace,
        reason="sufficient" if trace[-1]["stop"] else "limit",
        evidence=selected,
        answer=response["answer"],
        citations=urls,
    )


def judge(journal: Journal, question: str, reference: str, answer: str) -> Json:
    # Exclude the run name, trace, scores, answerability flag, budget and stop point.
    return call(journal, "judge", dict(question=question, reference=reference, answer=answer))
