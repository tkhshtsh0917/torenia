"""Version 2 of the bounded search protocol. Never consult evaluation labels while searching."""

from __future__ import annotations

import math
import re
from urllib.parse import urlsplit

from .journal import Journal, Json, key
from .loop import Torenia, check_ids, requirements, reserve, state
from .provider import NUMBERS, call


def split(j: Journal, question: str) -> list[str]:
    out = call(
        j,
        "decompose",
        {"question": question},
        prompt="単一の事実（年月を含む）または、人物・会社等の特定が先に必要な連鎖なら必ずdependent=true、requirements=[]。独立した複数の事実か比較ならdependent=false。各問だけで対象を特定できるよう元の固有名、指定出典、時点、条件、単位をそれぞれ保持して2〜3件に分ける。代名詞禁止。未知の答えを推測しない。",
        schema={"dependent": {"type": "boolean"}, "requirements": {"type": "array", "items": {"type": "string"}}},
    )
    parts = requirements(out)
    if out["dependent"] or any(w in p for w in ("その", "同社", "同市", "当該", "彼の", "彼女の") for p in parts):
        return []
    return parts


def route(p: float, tau: float, delta: float) -> tuple[bool, bool]:
    if not (0 <= p <= 1 and 0 < tau < 1 and 0.5 <= delta < 1):
        raise ValueError("invalid routing boundary")
    stop = p >= tau
    margin = abs(p - tau) / (1 - tau if stop else tau)
    return stop, stop != (p >= 0.5) or (1 + margin) / 2 < delta


def calibrate(z: float, t: float, negative: float) -> float:
    if not all(math.isfinite(x) and x > 0 for x in (t, negative)):
        raise ValueError("invalid temperature")
    return 1 / (1 + math.exp(-max(-700, min(700, z / (t if z >= 0 else negative)))))


def decide(
    selector: Torenia, q: str, pool: list[Json], parts: list[str], delta: float, t: float, negative: float
) -> Json:
    ps = [selector.predict(q, [d], True) for d in pool]
    values = [sum(i * p for i, p in enumerate(row)) for row in ps]
    matrix = [[selector.predict(part, [d], False, subquery=True)[1] for d in pool] for part in parts]
    keep = reserve(values, matrix)
    missing = [part for part, row in zip(parts, matrix, strict=True) if max(row) < 0.5]
    selected = [pool[i] for i in keep]
    raw = selector.predict(q, selected, False)[1]
    z = math.log(max(raw, 1e-9) / max(1 - raw, 1e-9))
    p = calibrate(z, t, negative)
    tau = calibrate(selector.threshold, t, negative)
    stop, ask = route(p, tau, delta)
    reply = None
    if ask:
        reply = call(
            selector.journal,
            "delegate",
            state(q, selected),
            prompt="あなたは回答役。提示資料だけで質問の全要件、対象、時点、指定出典を満たし、矛盾なく回答できる場合のみ true。",
            schema={"sufficient": {"type": "boolean"}},
        ).get("sufficient")
    return dict(
        keep=[i + 1 for i in keep],
        values=values,
        probabilities=ps,
        requirements=parts,
        requirement_scores=matrix,
        missing=missing,
        raw=raw,
        p=p,
        tau=tau,
        provisional=stop,
        delegated=ask,
        reply=reply,
        stop=reply is True if ask else stop,
    )


def required_host(question: str) -> str | None:
    """Explicit source instructions only. The topic alone is not a source constraint."""
    match = re.search(r"site:([a-zA-Z0-9.-]+)", question)
    if match:
        return match[1].lower()
    if re.search(r"日本語版(?:Wikipedia|ウィキペディア)(?:で|の.+?記事で|を使)", question, re.I):
        return "ja.wikipedia.org"
    return None


def draft(j: Journal, q: str, docs: list[Json]) -> Json:
    host = required_host(q)
    if host and not any(d["source"] == host for d in docs):
        return {"rejection": "host"}
    fields = {"text": {"type": "string"}, "citations": NUMBERS}
    schema = {
        "claims": {
            "type": "array",
            "items": {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False},
        }
    }
    claims = call(
        j,
        "claims",
        state(q, docs),
        prompt="提示資料のみを使い、全要件を満たす簡潔な日本語の回答を事実ごとの文に分け、各文を直接支える資料番号を添える。時点、単位、指定出典を守る。根拠が足りなければ空配列。",
        schema=schema,
    )["claims"]
    for c in claims:
        try:
            check_ids(c["citations"], len(docs))
        except ValueError:
            return {"rejection": "invalid citation"}
        if host and any(urlsplit(uri).hostname != host for i in c["citations"] for uri in docs[i - 1]["urls"]):
            return {"rejection": "host"}
        if not c["citations"] or not c["text"].strip():
            return {}
    if not claims:
        return {}
    verdict = call(
        j,
        "verify",
        dict(**state(q, docs), claims=claims),
        prompt="主張ごとに指定番号の資料本文の支持を順に判定（支持/反証/不足）。質問の全項目、対象、時点、精度、指定出典が満たされ、矛盾がない場合だけcomplete=true。",
        schema={
            "complete": {"type": "boolean"},
            "labels": {"type": "array", "items": {"type": "string", "enum": ["支持", "反証", "不足"]}},
        },
    )
    return dict(
        claims=claims,
        verdict=verdict,
        accepted=verdict["complete"] is True and verdict["labels"] == ["支持"] * len(claims),
    )


def run_verified(
    selector: Torenia,
    q: str,
    *,
    policy: str,
    force: bool = False,
    delta: float = 0.7,
    t: float = 1,
    negative: float = 1,
) -> Json:
    if policy not in ("rank", "retain", "redirect"):
        raise ValueError("invalid policy")
    j = selector.journal
    parts = split(j, q) if policy != "rank" else []
    pool: list[Json] = []
    trace: list[Json] = []
    selected: list[Json] = []
    query = q
    for n in range(3):
        start = len(j.trace)
        if trace:
            req = dict(**state(q, selected), past_queries=[s["query"] for s in trace])
            if policy == "redirect" and trace[-1].get("missing"):
                req["missing_requirements"] = trace[-1]["missing"]
            query = call(j, "plan", req)["query"].strip()
            if not 0 < len(query) <= 500:
                raise ValueError("invalid follow-up")
        web = call(j, "search", {"query": query}, attributed=True)
        for d in web["documents"]:
            d["id"] = key([d["urls"], d["text"]])
            if not any(d["id"] == other["id"] for other in pool):
                pool.append(d)
        step: Json = decide(selector, q, pool, parts, delta, t, negative) if pool else dict(keep=[], stop=False)
        selected = [pool[i - 1] for i in step["keep"]]
        candidate = draft(j, q, selected) if step["stop"] else {}
        accepted = candidate.get("accepted", False)
        action = "answer" if accepted else ("abstain" if n == 2 else "continue")
        trace.append(
            dict(
                **web, **step, query=query, selected=selected, candidate=candidate, action=action, calls=j.trace[start:]
            )
        )
        if accepted and not force:
            break
    final = next((s for s in trace if s["action"] == "answer"), trace[-1])
    claims = final["candidate"].get("claims", []) if final["action"] == "answer" else []
    return dict(
        trace=trace,
        decision=final["action"],
        rounds=trace.index(final) + 1,
        answer="".join(c["text"] for c in claims),
        claims=[dict(text=c["text"], sources=[final["selected"][i - 1] for i in c["citations"]]) for c in claims],
    )
