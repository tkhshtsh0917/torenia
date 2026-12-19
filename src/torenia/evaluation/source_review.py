"""Local excerpt selection for research traces. Never fetch URLs or read reference answers."""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from pathlib import Path
from urllib.parse import urlsplit

from .research.journal import Json
from .research.loop import Torenia, state
from .research.provider import call
from .research.verified import draft, required_host


def _terms(text: str) -> set[str]:
    text = re.sub(r"\s+", "", unicodedata.normalize("NFKC", text).casefold())
    return {text[i : i + 2] for i in range(len(text) - 1)}


def date_gap(question: str, answer: str) -> bool:
    """Flag incomplete Japanese year-month answers. This checks form only."""
    if not re.search("年(?:何)?月", question):
        return False
    text = unicodedata.normalize("NFKC", answer)
    months = re.findall(r"[0-9一二三四五六七八九十]+\s*月|\b\d{4}[-/.]\d{1,2}\b", text)
    multiple = any(k in question for k in ("どちら", "早い方", "それぞれ", "両方"))
    return len(months) < (2 if multiple else 1)


def passage(question: str, summary: str, text: str) -> Json | None:
    """Return one verbatim window. Question terms dominate summary-only numbers."""
    parts = _terms(question)
    hint = _terms(summary)
    nums = set(re.findall(r"\d{2,}", summary))
    best: Json | None = None
    for start in range(0, len(text), 100):
        raw = text[start : start + 200]
        terms = _terms(raw)
        q_hits = len(terms & parts)
        s_hits = len(terms & hint)
        matches = len(nums & set(re.findall(r"\d{2,}", raw)))
        if q_hits < 2 and s_hits < 4:
            continue
        score = q_hits * 3 + min(14, s_hits) + min(4, 2 * matches)
        if "年月" in question and re.search(r"年\s*\d{1,2}月", raw):
            score += 4
        if best is None or best["score"] < score:
            best = dict(start=start, end=start + len(raw), text=raw, score=score)
    return best


def enrich(question: str, document: Json, pages: Path) -> Json:
    """Keep attribution separate for every URL. Do not label the summary as verified."""
    matches = []
    host = required_host(question)
    for url in document["urls"]:
        path = pages / (hashlib.sha256(url.encode()).hexdigest() + ".json")
        if not path.exists():
            continue
        page = json.loads(path.read_text(encoding="utf-8"))
        if page["url"] != url:
            raise ValueError("wrong source page")
        final = urlsplit(page.get("final", url)).hostname
        if not final or (host and host != final) or not page.get("text") or not page.get("sha256"):
            continue
        hit = passage(question, document["text"], page["text"])
        if hit:
            matches.append(dict(**hit, url=url, host=final, sha256=page["sha256"]))
    if not matches:
        return document
    best = max(matches, key=lambda x: x["score"])
    return dict(
        document,
        excerpt=best,
        summary=document["text"],
        text=f"要約 {document['text']}\n原文抜粋（{best['host']}） {best['text']}",
    )


def follow_up(question: str, answer: str, rounds: int, *, doubt: bool = False) -> tuple[str, str | None]:
    """Suggest at most one additional query. Confidence-only retries are opt-in."""
    if not 1 <= rounds <= 3:
        raise ValueError("expected round 1 to 3")
    reason = ""
    if not answer:
        reason = "incomplete"
    elif date_gap(question, answer):
        reason = "month"
    elif "年度" in answer and "年度" not in question and "年" in question:
        reason = "fiscal"
    elif any(k in answer for k in ("不明", "特定でき", "記載されていません", "または", "ただし、資料")):
        reason = "uncertain"
    elif doubt:
        reason = "doubt"
    if not reason or rounds == 3:
        return reason, None
    suffix = {
        "month": "公式 開始 設立 年月 月まで明記",
        "fiscal": "初回実施日 西暦 年月日 公式",
        "incomplete": "一次資料 公式 正式名称 詳細",
        "uncertain": "一次資料 公式 正確な記録",
        "doubt": "一次資料 公式 初出 記録",
    }[reason]
    host = required_host(question)
    prefix = f"site:{host} " if host else ""
    return reason, prefix + question + " " + suffix


def compare_stops(selector: Torenia, question: str, selected: list[Json]) -> Json:
    """Measure both gates and the downstream answer on the exact same ordered evidence.

    Never condition the draft on either decision. Grade separately after replay.
    """
    if len(selected) > 3:
        raise ValueError("at most three documents")
    if not selected:
        return dict(raw=0, provisional=False, judge={"sufficient": False}, answer="", candidate={}, tor=[], ids=[])
    j = selector.journal
    start = len(j.trace)
    p = selector.predict(question, selected, False)[1]
    tor = j.trace[start:]
    start = len(j.trace)
    judge = call(
        j,
        "delegate",
        state(question, selected),
        prompt="あなたは回答役。提示資料だけで質問の全要件、対象、時点、指定出典を満たし、矛盾なく回答できる場合のみ true。",
        schema={"sufficient": {"type": "boolean"}},
    )
    ids = j.trace[start:]
    b = draft(j, question, selected, keyed=True)
    answer = "".join(c["text"] for c in b["claims"]) if b.get("accepted") else ""
    logit = math.log(max(p, 1e-9) / max(1 - p, 1e-9))
    return dict(
        raw=p, provisional=logit >= selector.threshold, judge=judge, tor=tor, ids=ids, candidate=b, answer=answer
    )


def reserve_fresh(keep: list[int], previous: int, total: int, *, has_parts: bool) -> list[int]:
    """For unsplit questions keep one newly found source if all top picks are old.

    IDs are one-based, in order of first discovery. This is an experimental
    control for later hops whose documents rarely mention the original subject.
    """
    if (
        not 0 <= previous <= total
        or len(keep) > 3
        or len(set(keep)) != len(keep)
        or any(type(i) is not int or not 1 <= i <= total for i in keep)
    ):
        raise ValueError("invalid prefix or selection")
    if has_parts or not keep or previous == total or max(keep) > previous:
        return keep
    return [*keep[:2], previous + 1]
