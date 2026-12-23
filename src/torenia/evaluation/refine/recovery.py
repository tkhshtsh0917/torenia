"""Offline recovery candidates for a single prefix. No retrieval or automatic answer approval."""

from __future__ import annotations

import math
from pathlib import Path
from urllib.parse import urlsplit

from ..research.journal import Json, key
from ..research.loop import reserve
from ..research.verified import required_host
from .citations import ballot, source
from .policy import attributed, eligible
from .queries import source_host as source_host
from .queries import targeted


def _allowed(doc: Json, host: str | None) -> bool:
    return eligible(doc, host) and all(urlsplit(u).scheme == "https" and urlsplit(u).hostname for u in doc["urls"])


def observe(question: str, prefix: list[Json], pages: Path) -> Json:
    """Project a rejected prefix into planning data and private, source-bound alternatives."""
    if not question.strip() or not prefix or any(s["action"] != "continue" for s in prefix):
        raise ValueError("expected an unfinished search")
    step = prefix[-1]
    host = source_host(question)
    selected = step["selected"]
    parts = step.get("requirements", [])
    request: Json = dict(
        question=question,
        required_host=host,
        past_queries=[s["query"] for s in prefix],
        requirements=parts,
        missing_requirements=step["missing"],
        decomposition="split" if parts else "unresolved",
        failed=[],
        evidence=[],
    )
    bad = set()
    for i, d in enumerate(selected, 1):
        if _allowed(d, host):
            request["evidence"].append(dict(number=i, source=d["source"], title=d["title"], text=d["text"]))
        else:
            bad.add(i)
    candidate = step["candidate"]
    vote = candidate.get("originals")
    rereads = []
    protected = set()
    if vote is not None:
        claims = candidate["claims"]
        if vote["accepted"] or any(
            not c["citations"] or any(type(i) is not int or not 1 <= i <= len(selected) for i in c["citations"])
            for c in claims
        ):
            raise ValueError("invalid rejection or citation")
        entries = ballot(question, attributed(claims, selected), pages)["claims"]
        if key(entries) != vote["snapshot"]:
            raise ValueError("originals changed since review")
        for n, (entry, ok, claim) in enumerate(zip(entries, vote["supported"], claims, strict=True), 1):
            if type(ok) is not bool:
                raise ValueError("expected binary review")
            if ok:
                protected.update(claim["citations"])
                continue
            statuses = []
            for src in entry["sources"]:
                url = src["url"]
                refs = [i for i in claim["citations"] if url in selected[i - 1]["urls"]]
                if (
                    bad.intersection(refs)
                    or src.get("error") == "source"
                    or (host and src.get("final") and src["host"] != host)
                ):
                    status = "source_mismatch"
                elif src["passages"]:
                    status = "review_support"
                elif src["error"] == "no_excerpt":
                    status = "window"
                else:
                    status = "unavailable"
                statuses.append(dict(citations=refs, status=status, has_passages=status == "review_support"))
                if status not in ("window", "review_support"):
                    continue
                spans = tuple((p["start"], p["end"]) for p in src["passages"])
                alt = source(
                    question, entry["text"], url, pages, exclude=spans, lengths=(460, 460) if spans else (230, 230)
                )
                if any(alt.get(k) != src[k] for k in ("sha256", "text_sha256", "final", "url")):
                    raise ValueError("inconsistent reread")
                if alt["passages"] and not alt["passages"][0].get("unmatched"):
                    rereads.append(dict(claim_number=n, citations=refs, original=src, alternative=alt))
            request["failed"].append(dict(number=n, claim=entry["text"], sources=statuses))
        if not request["failed"]:
            raise ValueError("missing rejected claim")
        reason = "originals"
    elif step["stop"]:
        reason = "draft_rejected"
    elif not selected:
        reason = "no_eligible"
    elif step.get("delegated"):
        reason = "veto"
    elif step["missing"]:
        reason = "missing"
    else:
        reason = "low_covered" if parts else "no_split"
    request["reason"] = "source_mismatch" if bad else reason
    return dict(request=request, rereads=[] if bad else rereads, protected=sorted(protected))


def swaps(
    question: str, pool: list[Json], step: Json, *, protected: set[str], incoming: set[str] | None = None
) -> list[Json]:
    """Enumerate one-for-one replacements in acquisition order. Keep witnesses for covered requirements."""
    values, rows = step["values"], step["requirement_scores"]
    ids = [d["id"] for d in pool]
    if (
        len(values) != len(pool)
        or len(ids) != len(set(ids))
        or len(rows) != len(step["requirements"])
        or any(len(row) != len(pool) or any(not 0 <= v <= 1 for v in row) for row in rows)
        or not all(math.isfinite(v) for v in values)
    ):
        raise ValueError("inconsistent pool scores")
    keep = sorted(reserve(values, rows))
    if [i + 1 for i in keep] != step["keep"] or [pool[i] for i in keep] != step["selected"]:
        raise ValueError("unexpected citation order")
    host = source_host(question)
    covered = [row for row in rows if any(row[i] >= 0.5 for i in keep)]
    options = []
    for j in range(len(pool)):
        if j in keep or (incoming is not None and ids[j] not in incoming):
            continue
        for i in sorted(keep, key=lambda i: (values[i], i)):
            new = sorted((set(keep) - {i}) | {j})
            if not protected.issubset(ids[k] for k in new) or not all(_allowed(pool[k], host) for k in new):
                continue
            if any(max(row[k] for k in new) < 0.5 for row in covered):
                continue
            # The next reader must redraft. Old citation numbers refer only to the previous selection.
            options.append(dict(added=j + 1, removed=i + 1, keep=[k + 1 for k in new]))
            break
    return options


def plan(
    question: str,
    prefix: list[Json],
    pages: Path,
    *,
    fixed_url: str | None = None,
    conflict: bool = False,
    search: tuple[str, str, str] | None = None,
    anchors: tuple[str, ...] = (),
) -> Json:
    """Build a bounded menu for the next planner. Use only the acquired prefix and reviewed pages.

    A known conflict is an explicit input from a separate review, never inferred from a binary rejection.
    Returned indices address the accompanying local arrays, never a different search or future pool.
    """
    if fixed_url is not None and (urlsplit(fixed_url).scheme != "https" or not urlsplit(fixed_url).hostname):
        raise ValueError("invalid fixed URL")
    observed = observe(question, prefix, pages)
    req = observed["request"]
    step = prefix[-1]
    pool: dict[str, Json] = {}
    for s in prefix:
        for doc in s["documents"]:
            if eligible(doc, required_host(question)):
                pool.setdefault(doc["id"], doc)
    locked = {step["selected"][i - 1]["id"] for i in observed["protected"]}
    options = (
        swaps(question, list(pool.values()), step, protected=locked) if pool and not fixed_url and not conflict else []
    )
    alternatives = (
        [r for r in observed["rereads"] if not fixed_url or r["original"]["url"] == fixed_url] if not conflict else []
    )
    menu: list[Json] = [dict(action="hold")]
    if not conflict and not fixed_url:
        if req["decomposition"] == "unresolved" and not req["failed"]:
            menu.append(dict(action="inspect_requirements"))
        if search is not None:
            objective, subject, proposal = search
            term = targeted(req, objective, subject, proposal, anchors=anchors)
            if term:
                menu.append(dict(action="search", query=term, objective=objective, subject=subject))
        menu.extend(dict(action="swap", index=i) for i in range(len(options)))
    menu.extend(dict(action="reread", index=i) for i in range(len(alternatives)))
    return dict(request=req, menu=menu, swaps=options, rereads=alternatives, pool=list(pool.values()))


def prepare(planned: Json, choice: int) -> Json:
    """Materialize one local branch by menu position. Never accept generated URLs or indices.

    Only the request is planner input. Keep provenance local. A review receives the old passages
    plus one new span. A change in selection requires a new draft with fresh citation numbers.
    """
    if type(choice) is not int or not 0 <= choice < len(planned["menu"]):
        raise ValueError("unavailable recovery action")
    entry = planned["menu"][choice]
    req = planned["request"]
    action = entry["action"]
    if action == "swap":
        option = planned["swaps"][entry["index"]]
        docs = [planned["pool"][i - 1] for i in option["keep"]]
        if not all(_allowed(d, req["required_host"]) for d in docs):
            raise ValueError("invalid source for redraft")
        return dict(action="redraft", question=req["question"], selected=docs)
    if action == "reread":
        pair = planned["rereads"][entry["index"]]
        claim = next(c for c in req["failed"] if c["number"] == pair["claim_number"])
        src = pair["original"]
        passages = [*src["passages"], pair["alternative"]["passages"][0]]
        return dict(
            action="review",
            question=req["question"],
            claim=claim["claim"],
            citations=pair["citations"],
            source=dict(src, passages=passages, error=None),
        )
    if action not in {"hold", "inspect_requirements", "search"}:
        raise ValueError("unknown recovery action")
    return dict(entry)
