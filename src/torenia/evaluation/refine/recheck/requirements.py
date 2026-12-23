"""Opt-in, offline checks on an already reviewed draft. Never upgrade a failed source vote."""

from __future__ import annotations

import re
import unicodedata
from urllib.parse import urlsplit

from ...research.journal import Json, key
from ..queries import _compact, source_host

_MONTH = r"(?:0?[1-9]|1[0-2])"
_DAY = r"(?:0?[1-9]|[12]\d|3[01])"
_YM = rf"(?:\d{{4}}|(?:令和|平成|昭和|大正|明治)(?:元|\d{{1,2}}))年{_MONTH}月"
_ISO = rf"(?<!\d)\d{{4}}[-/]{_MONTH}"
_DATE = rf"(?:{_YM}{_DAY}日|{_ISO}[-/]{_DAY}(?!\d))"
_MD = rf"(?<!\d){_MONTH}月{_DAY}日"


def _date_gap(question: str, claims: list[str]) -> bool:
    if "年月日" in question or "何年何月何日" in question:
        pattern = _DATE
    elif "年月" in question or "何年何月" in question:
        pattern = rf"(?:{_YM}|{_ISO}(?!\d))"
    elif "何月何日" in question:
        pattern = _MD
    else:
        return False
    # Count requested values separately when a comparison explicitly asks for both.
    matches = sum(len(re.findall(pattern, c)) for c in claims)
    both = re.search(r"どちら|比べ", question) and re.search(r"それぞれ|両方|各", question)
    shared = any(re.search(r"同日|同じ|いずれも|ともに", c) for c in claims)
    return matches < (2 if both and not shared else 1)


def _ambiguous_column(question: str, claim: str, passages: list[str]) -> bool:
    # Flattening a table can put values under the wrong heading. Do not guess the column.
    if "方式" not in question or "方式" not in claim:
        return False
    for date in re.findall(_MD, claim):
        hits = [p for p in passages if date in p]
        if hits and all(p.count("方式") >= 2 and re.search(r"\d+月\d+日", p.replace(date, "")) for p in hits):
            return True
    return False


def requirement_gaps(question: str, entries: list[Json]) -> list[str]:
    """Flag high-risk omissions for review. Absence of flags is never sufficient evidence."""
    q = _compact(question)
    texts = [_compact(e["text"]) for e in entries]
    issues = ["date_precision"] if _date_gap(q, texts) else []
    # Bare digits in a day or clock time do not identify an edition. Also allow
    # rows in a numbered chronology, where the edition is followed by the year.
    for number in re.findall(r"第(\d+)回", q):
        marker = rf"(?:第{number}回|(?<!\d){number}回|(?<!\d){number}\s+\d{{4}}(?!\d))"
        if not any(
            re.search(marker, unicodedata.normalize("NFKC", p["text"]))
            for e in entries
            for src in e["sources"]
            for p in src["passages"]
        ):
            issues.append("unverified_edition")
    for e, claim in zip(entries, texts, strict=True):
        passages = [_compact(p["text"]) for s in e["sources"] for p in s["passages"]]
        if "表記" in q or "原文のまま" in q:
            quotes = re.findall(r'「([^」]+)」|“([^”]+)”|"([^"]+)"', unicodedata.normalize("NFKC", e["text"]))
            for words in quotes:
                literal = _compact("".join(words))
                if literal and literal not in q and not any(literal in p for p in passages):
                    issues.append("unverified_quote")
        if "所在区" in q or "区名" in q:
            for ward in re.findall(r"(?:市|都)([一-龥々ヶ]{1,8}区)(?=です|だ|である|。|、|$)", claim):
                if not any(ward in p for p in passages):
                    issues.append("unverified_location")
        if _ambiguous_column(q, claim, passages):
            issues.append("column_alignment")
    return sorted(set(issues))


def assess(question: str, step: Json, entries: list[Json], *, try_draft: bool = False) -> Json:
    """Use the sufficiency threshold for routing. Keep explicit vetoes and require both reviews.

    With try_draft, a low-score prefix may incur the cost of drafting and verifying a response.
    The caller supplies only that first draft and its original, immutable citation ballot.
    """
    cand = step["candidate"]
    if type(step["stop"]) is not bool or type(try_draft) is not bool:
        raise ValueError("invalid routing flags")
    flags = set(requirement_gaps(question, entries))
    if step.get("delegated") and step.get("reply") is not True:
        flags.add("delegate_veto")
    if not step["stop"] and not try_draft:
        flags.add("below_gate")
    verdict = cand.get("verdict", {})
    claims = cand.get("claims", [])
    if any(v == "反証" for v in verdict.values()):
        flags.add("conflict")
    if (
        not claims
        or verdict.get("complete") is not True
        or any(verdict.get(f"claim{i}") != "支持" for i in range(1, len(claims) + 1))
    ):
        flags.add("draft")
    original = cand.get("originals")
    if original is None:
        flags.add("unreviewed")
    else:
        if original["snapshot"] != key(entries) or len(entries) != len(claims):
            raise ValueError("changed ballot")
        host = source_host(question)
        docs = step["selected"]
        for claim, entry, supported in zip(claims, entries, original["supported"], strict=True):
            refs = claim["citations"]
            if not refs or any(type(i) is not int or not 1 <= i <= len(docs) for i in refs):
                raise ValueError("invalid citation")
            urls = list(dict.fromkeys(u for i in refs for u in docs[i - 1]["urls"]))
            if entry["text"] != claim["text"] or [s["url"] for s in entry["sources"]] != urls:
                raise ValueError("claim or sources changed")
            if host and any(urlsplit(u).hostname != host for u in urls):
                flags.add("source_mismatch")
            available = False
            for src in entry["sources"]:
                if not src["passages"]:
                    continue
                for u in [src["url"], src["final"]]:
                    link = urlsplit(u)
                    if link.scheme != "https" or not link.hostname or (host and link.hostname != host):
                        flags.add("source_mismatch")
                if src.get("error") or src.get("host") != urlsplit(src["final"]).hostname:
                    flags.add("source_mismatch")
                available |= any(p["text"].strip() for p in src["passages"])
            if not available:
                flags.add("unavailable")
            elif supported is not True:
                flags.add("unsupported")
        if not (original.get("accepted") is True and cand.get("accepted") is True):
            flags.add("rejected")
    return dict(accept=not flags, issues=sorted(flags))
