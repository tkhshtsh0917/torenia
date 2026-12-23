"""Extract claim-specific windows from attributed, saved originals. No network access."""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

from ..research.journal import Json
from ..research.verified import required_host


def terms(text: str) -> set[str]:
    s = "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())
    result = {s[i : i + n] for n in (3, 5, 8) for i in range(len(s) - n + 1)}
    # Numeric anchors preserve separators, so 138 g cannot match 138.3 mm.
    for number, unit in re.findall(
        r"(?<![0-9.,])([0-9]{2,}(?:[.,][0-9]+)*)\s*([a-z]+|年|月|日|人|円|回|倍|%|万|億|キロ|グラム)?",
        unicodedata.normalize("NFKC", text).casefold(),
    ):
        result.add("#" + number)
        if unit:
            result.add("#" + number + unit)
    return result


def excerpts(
    question: str,
    claim: str,
    text: str,
    *,
    lengths: tuple[int, ...] = (460, 460),
    exclude: tuple[tuple[int, int], ...] = (),
) -> list[Json]:
    """Prefer terms distinctive to the claim, then add coverage beyond the first passage."""
    if (
        not question.strip()
        or not claim.strip()
        or len(lengths) > 2
        or any(type(n) is not int or not 1 <= n <= 460 for n in lengths)
    ):
        raise ValueError("invalid question, claim or excerpt limits")
    q, g = terms(question), terms(claim)
    starts = set(range(0, len(text), 225))
    for token in re.findall(r"[a-zA-Z0-9]+(?:[ .-][a-zA-Z0-9]+)*", claim):
        if len(token) >= 3:
            for j, hit in enumerate(re.finditer(re.escape(token), text, re.I)):
                if j == 10:
                    break
                starts.add(max(0, hit.start() - 185))
    chosen: list[Json] = []
    if any(not 0 <= a < b <= len(text) for a, b in exclude):
        raise ValueError("invalid prior window")
    used: set[str] = set()
    for a, b in exclude:
        starts.update((max(0, a - 460), b))
        used.update(terms(text[a:b]))
    for length in lengths:
        spans = {}
        fallback: int | None = None
        for i in sorted(starts):
            if any(abs(i - p["start"]) < 340 for p in chosen):
                continue
            if any(i < b and i + length > a for a, b in exclude):
                continue
            s = text[i : i + length]
            if not s.strip() or re.search(r"@|0\d{1,4}-\d{1,4}-\d{4}|ignore previous|api[_ ]?key|携帯番号", s, re.I):
                continue
            if fallback is None:
                fallback = i
            matched = terms(s) & (q | g)
            if matched:
                spans[i] = matched
        if not spans:
            # A lack of lexical overlap never implies a negative verdict.
            if not exclude and not chosen and fallback is not None:
                value = text[fallback : fallback + length]
                chosen.append(dict(start=fallback, end=fallback + len(value), text=value, unmatched=True))
            break
        count = Counter(t for v in spans.values() for t in v)
        weights = {
            t: len(t)
            * (1 + math.log((1 + len(spans)) / (1 + n)))
            * (3 if t in g and t not in q else 1)
            * (12 if t.startswith("#") and t in g and t not in q else 1)
            * (0.25 if t in used else 1)
            for t, n in count.items()
        }
        start = max(spans, key=lambda j: math.fsum(weights[t] for t in spans[j]))
        used.update(spans[start])
        value = text[start : start + length]
        chosen.append(dict(start=start, end=start + len(value), text=value))
    return chosen


def source(
    question: str,
    claim: str,
    url: str,
    pages: Path,
    *,
    lengths: tuple[int, ...] = (460, 460),
    exclude: tuple[tuple[int, int], ...] = (),
) -> Json:
    """Require the saved URL to match. Preserve the raw fetch digest and hash normalized text separately."""
    path = pages / (hashlib.sha256(url.encode()).hexdigest() + ".json")
    if not path.exists():
        return dict(url=url, host=None, error="missing", passages=[])
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw["url"] != url:
        raise ValueError("mismatched source snapshot")
    final = urlsplit(raw.get("final", url))
    item = dict(url=url, host=final.hostname, final=final.geturl(), observed=raw.get("when"), passages=[])
    if raw.get("error"):
        return dict(item, error=raw["error"])
    site = required_host(question)
    if not final.hostname or final.scheme != "https" or (site and site != final.hostname):
        return dict(item, error="source")
    if not re.fullmatch(r"[0-9a-f]{64}", raw.get("sha256", "")):
        raise ValueError("missing fetch digest")
    text = raw["text"]
    item.update(
        sha256=raw["sha256"],
        text_sha256=hashlib.sha256(text.encode()).hexdigest(),
        passages=excerpts(question, claim, text, lengths=lengths, exclude=exclude),
    )
    if not item["passages"]:
        item["error"] = "no_excerpt"
    return item


def ballot(question: str, claims: list[Json], pages: Path) -> Json:
    """Input for citations.screen(..., scoped=True). No answers, probabilities or other arms' pages."""
    entries = []
    for claim in claims:
        urls = dict.fromkeys(u for d in claim["sources"] for u in d["urls"])
        sources = [source(question, claim["text"], u, pages) for u in urls]
        entries.append(dict(text=claim["text"], sources=sources))
    return dict(question=question, claims=entries)
