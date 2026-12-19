"""Versioned bounded search protocol. Never consult evaluation labels while searching."""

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


def rescale(row: list[float], temperature: float) -> list[float]:
    """Rescale one categorical prediction, preserving the unmodified v2 path."""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("invalid task temperature")
    if temperature == 1:
        return row
    peak = max(row)
    weights = [(x / peak) ** (1 / temperature) for x in row]
    total = sum(weights)
    return [x / total for x in weights]


def decide(
    selector: Torenia,
    q: str,
    pool: list[Json],
    parts: list[str],
    delta: float,
    t: float,
    negative: float,
    usefulness: float = 1,
    subquery: float = 1,
) -> Json:
    ps = [rescale(selector.predict(q, [d], True), usefulness) for d in pool]
    values = [sum(i * p for i, p in enumerate(row)) for row in ps]
    matrix = [[rescale(selector.predict(part, [d], False, subquery=True), subquery)[1] for d in pool] for part in parts]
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


def verify_fields(j: Journal, q: str, docs: list[Json], claims: list[Json]) -> Json:
    fields = {f"claim{i}": c for i, c in enumerate(claims, 1)}
    labels = ["支持", "反証", "不足"]
    result = call(
        j,
        "check_fields",
        dict(**state(q, docs), claims=fields),
        prompt="主張ごとに指定番号の資料本文の支持を判定（支持/反証/不足）。質問の全項目、対象、時点、精度、指定出典が満たされ、矛盾がない場合だけcomplete=true。",
        schema={"complete": {"type": "boolean"}, **{k: {"type": "string", "enum": labels} for k in fields}},
    )
    valid = (
        set(result) == {"complete", *fields}
        and type(result["complete"]) is bool
        and all(result[k] in labels for k in fields)
    )
    if not valid:
        return dict(claims=claims, verdict=result, accepted=False, rejection="invalid verdict")
    return dict(claims=claims, verdict=result, accepted=result["complete"] and all(result[k] == "支持" for k in fields))


def draft(j: Journal, q: str, docs: list[Json], *, keyed: bool = False) -> Json:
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
    if keyed:
        return verify_fields(j, q, docs, claims)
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
    keyed: bool = False,
    usefulness: float = 1,
    subquery: float = 1,
) -> Json:
    if policy not in ("rank", "retain", "redirect", "reader", "repair", "guard"):
        raise ValueError("invalid policy")
    j = selector.journal
    parts = split(j, q) if policy not in ("rank", "reader") else []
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
            if policy in ("repair", "guard"):
                prior = trace[-1]
                req.update(
                    missing_requirements=prior.get("missing", []),
                    required_host=required_host(q),
                    instruction="再確認では対象と事実の関係、必須の日付精度、指定サイトを保ち、未確認の条件を優先する。",
                )
                if prior["candidate"].get("claims"):
                    req["unverified_claims"] = prior["candidate"]["claims"]
                    req["check"] = prior["candidate"].get("constraint", prior["candidate"]["verdict"])
            query = call(j, "plan", req)["query"].strip()
            host = required_host(q)
            if policy in ("repair", "guard") and host and f"site:{host}" not in query:
                query = f"site:{host} {query}"
            if not 0 < len(query) <= 500:
                raise ValueError("invalid follow-up")
        web = call(j, "search", {"query": query}, attributed=True)
        for d in web["documents"]:
            d["id"] = key([d["urls"], d["text"]])
            if not any(d["id"] == other["id"] for other in pool):
                pool.append(d)
        step: Json = dict(keep=[], stop=False)
        if pool and policy == "reader":
            step = call(j, "reader", state(q, pool))
            check_ids(step["keep"], len(pool))
            if len(step["keep"]) > 3:
                step = dict(step, requested=step["keep"], keep=step["keep"][:3])
            if type(step["stop"]) is not bool or (not step["keep"] and step["stop"]):
                raise ValueError("invalid reader selection")
        elif pool:
            step = decide(selector, q, pool, parts, delta, t, negative, usefulness, subquery)
        selected = [pool[i - 1] for i in step["keep"]]
        candidate = draft(j, q, selected, keyed=keyed) if step["stop"] else {}
        if policy == "guard" and candidate.get("accepted"):
            constraint = call(
                j,
                "constraint",
                dict(**state(q, selected), claims=candidate["claims"]),
                prompt="逐一照合し、指定された資料番号の記述に即して、対象・属性の対応、因果や順序、単位・日付の精度、比較の各値、指定出典を点検。類似対象や別イベント、年度と暦年の混同、必要情報の欠落、矛盾、推測は不可。全項目が確認できればgapは空文字。そうでなければ未確認の要件だけを短く記す。答えは推測しない。",
                schema={"gap": {"type": "string"}},
            )
            candidate["constraint"] = constraint
            candidate["accepted"] = constraint == {"gap": ""}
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
