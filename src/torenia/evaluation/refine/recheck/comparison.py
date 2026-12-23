"""Audit comparison premises against immutable passages before comparing typed values.

These checks locate candidates for review. A matching number never establishes entailment.
Offsets index the stored extracted text, not the bytes of the response.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import asdict, dataclass
from datetime import date
from fractions import Fraction
from typing import Literal
from urllib.parse import urlsplit

from ...research.journal import Json
from ..queries import source_host

Unit = Literal["year", "month", "date", "month_day", "length", "mass", "time", "days", "people", "orbit"]
_SCALE: dict[str, dict[str, int | Fraction]] = {
    "length": {"km": 1000, "キロメートル": 1000, "m": 1, "メートル": 1, "cm": Fraction(1, 100)},
    "mass": {"kg": 1000, "g": 1, "グラム": 1},
    "time": {"秒": 1, "分": 60, "時間": 3600},
    "people": {"人": 1, "名": 1},
    "days": {"日": 1},
    "orbit": {"地球年": 1},
}


def _norm(text: str) -> str:
    return unicodedata.normalize("NFKC", text).lower()


@dataclass(frozen=True)
class Fact:
    subject: str
    attribute: str
    unit: Unit
    value: str
    qualifiers: tuple[str, ...] = ()


@dataclass(frozen=True)
class Witness:
    fact: Fact
    value_start: int
    value_end: int
    url: str
    final: str
    digest: str
    start: int
    end: int
    text: str
    page: int | None


def amount(text: str, unit: Unit) -> Fraction:
    """Compare exact quantities. Reject ranges, bare numbers and mixed precision."""
    if len(text) > 128 or re.search(r"\d\s+\d", text):
        raise ValueError("ambiguous or oversized quantity")
    s = "".join(_norm(text).split())
    if unit in ("date", "year", "month", "month_day"):
        if unit == "year" and re.fullmatch(r"[1-9]\d{0,3}年", s):
            return Fraction(int(s[:-1]))
        if unit == "month" and (m := re.fullmatch(r"(\d{4})年(\d{1,2})月", s)):
            return Fraction(date(int(m[1]), int(m[2]), 1).toordinal())
        if unit == "month_day" and (m := re.fullmatch(r"(\d{1,2})月(\d{1,2})日", s)):
            return Fraction(date(2000, int(m[1]), int(m[2])).toordinal())
        if unit == "date":
            m = re.fullmatch(r"(\d{3,4})年(\d{1,2})月(\d{1,2})日", s) or re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", s)
            if m:
                return Fraction(date(*map(int, m.groups())).toordinal())
        raise ValueError("invalid date precision")
    if unit == "time" and (m := re.fullmatch(r"(?:(\d+)時間)?(\d+)分(\d{1,2})秒", s)):
        if int(m[3]) >= 60 or (m[1] and int(m[2]) >= 60):
            raise ValueError("invalid duration")
        return Fraction(int(m[1] or "0") * 3600 + int(m[2]) * 60 + int(m[3]))
    m = re.fullmatch(r"((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)([^0-9.,]+)", s)
    if not m or m[2] not in _SCALE.get(unit, {}):
        raise ValueError("wrong quantity or unit")
    return Fraction(m[1].replace(",", "")) * _SCALE[unit][m[2]]


def compare(left: Fact, right: Fact) -> int:
    """Return -1, 0, 1 for the first quantity relative to the second, without assigning truth."""
    if left.unit != right.unit or left.attribute != right.attribute or not left.attribute.strip():
        raise ValueError("incomparable attributes")
    if (
        not left.subject.strip()
        or not right.subject.strip()
        or (left.subject, left.qualifiers) == (right.subject, right.qualifiers)
    ):
        raise ValueError("indistinguishable subjects")
    a, b = amount(left.value, left.unit), amount(right.value, right.unit)
    return (a > b) - (a < b)


def locate(
    question: str,
    fact: Fact,
    src: Json,
    body: str,
    *,
    aliases: tuple[str, ...] = (),
    attributes: tuple[str, ...] = (),
    limit: int = 2,
) -> list[Witness]:
    """Return bounded, verbatim leads on one cited page. Keep the caller's subject and qualifiers explicit."""
    if not 1 <= limit <= 5 or any(
        not s.strip() for s in (fact.subject, fact.attribute, *fact.qualifiers, *aliases, *attributes)
    ):
        raise ValueError("invalid anchors")
    host = source_host(question)
    for url in (src["url"], src["final"]):
        u = urlsplit(url)
        if u.scheme != "https" or not u.hostname or (host and u.hostname != host):
            raise ValueError("wrong source")
    digest = hashlib.sha256(body.encode()).hexdigest()
    if digest != src["text_sha256"]:
        raise ValueError("changed source")
    amount(fact.value, fact.unit)
    # Character offsets must survive normalization. Locate the raw span before folding text.
    value = "".join(_norm(fact.value).split())
    if len(value) > 64:
        raise ValueError("oversize value")
    forms = []
    for c in value:
        variants = {c, c.upper()}
        if "!" <= c <= "~":
            variants.update(chr(ord(x) + 0xFEE0) for x in (c, c.upper()))
        forms.append("[" + re.escape("".join(sorted(variants))) + "]")
    suffix = r"(?![a-zA-Zａ-ｚＡ-Ｚ0-9０-９])" if fact.unit not in ("year", "month") else ""
    pattern = r"(?<![\d.,．，+＋－\-−])" + r"[^\S\f]{0,3}".join(forms) + suffix
    candidates = []
    for m in re.finditer(pattern, body):
        if re.search(r"\d\s+\d", m[0]):
            continue
        start = max(body.rfind("\f", 0, m.start()) + 1, m.start() - 340)
        sep = body.find("\f", m.end())
        end = min(len(body) if sep < 0 else sep, m.end() + 150)
        span = body[start:end]
        folded = "".join(_norm(span).split())
        if not any("".join(_norm(a).split()) in folded for a in (fact.subject, *aliases)):
            continue
        if not any("".join(_norm(a).split()) in folded for a in (fact.attribute, *attributes)):
            # A column heading can precede the row. Keep the subject and qualifiers local.
            start = max(body.rfind("\f", 0, m.start()) + 1, m.start() - 460)
            span = body[start:end]
            header = "".join(_norm(span).split())
            if not any("".join(_norm(a).split()) in header for a in (fact.attribute, *attributes)):
                continue
        if not all("".join(_norm(a).split()) in folded for a in fact.qualifiers):
            continue
        candidates.append(
            Witness(
                fact,
                m.start(),
                m.end(),
                src["url"],
                src["final"],
                digest,
                start,
                end,
                span,
                body.count("\f", 0, start) + 1 if "\f" in body else None,
            )
        )
        if len(candidates) >= limit:
            break
    return candidates


def review_pair(
    left: Fact,
    right: Fact,
    claimed: int,
    *,
    support: tuple[bool | None, bool | None],
    cited: frozenset[str],
    witnesses: tuple[list[Witness], list[Witness]],
) -> Json:
    """Check the operator, both premise reviews and the URLs cited for the conclusion.

    Pass only reviewed witnesses for each supported premise. A consistent relation
    says nothing about other claims, qualifiers not encoded in the facts, or the
    underlying reviewers' accuracy.
    """
    if type(claimed) is not int or claimed not in (-1, 0, 1) or len(support) != 2 or len(witnesses) != 2:
        raise ValueError("invalid relation or missing premise")
    for fact, rows, decision in zip((left, right), witnesses, support, strict=True):
        if decision is not None and type(decision) is not bool:
            raise ValueError("invalid support")
        for row in rows:
            if (
                row.fact != fact
                or row.start < 0
                or row.end - row.start != len(row.text)
                or not row.start <= row.value_start < row.value_end <= row.end
                or amount(row.text[row.value_start - row.start : row.value_end - row.start], fact.unit)
                != amount(fact.value, fact.unit)
            ):
                raise ValueError("mismatched witness")
    order = compare(left, right)
    missing = [i for i, rows in enumerate(witnesses) if not rows]
    uncited = [i for i, rows in enumerate(witnesses) if rows and not any(row.url in cited for row in rows)]
    unresolved = [i for i, v in enumerate(support) if v is not True]
    status = "inconsistent" if claimed != order else "review" if missing or uncited or unresolved else "consistent"
    return dict(
        facts=[asdict(left), asdict(right)],
        witnesses=[[asdict(w) for w in rows] for rows in witnesses],
        support=list(support),
        missing=missing,
        uncited=uncited,
        unresolved=unresolved,
        claimed=claimed,
        computed=order,
        status=status,
    )
