"""Conservative gates for proposed queries. A veto requests review and never determines truth."""

from __future__ import annotations

import re
import unicodedata
from fractions import Fraction

from ..research.journal import Json
from ..research.verified import required_host


def source_host(question: str) -> str | None:
    """Extend the baseline's explicit source instructions for this experiment only."""
    text = unicodedata.normalize("NFKC", question)
    hosts = set(re.findall(r"site:([a-z0-9.-]+)", text.lower()))
    versions = set(re.findall(r"(日本語|英語)版\s*(?:Wikipedia|ウィキペディア)", text, re.I))
    if versions and (
        re.search(
            r"記事(?:以外|(?:を|に)(?:除|使わ|頼ら))|(?:Wikipedia|ウィキペディア)(?:を使わ|以外|を除)", text, re.I
        )
        or ("日本語版" in text and "英語版" in text)
    ):
        raise ValueError("review ambiguous source instruction")
    for lang in re.findall(
        r"(日本語|英語)版\s*(?:Wikipedia|ウィキペディア)\s*(?:による|によれ|に基づ|を使|にある|記載|で(?:紹介|解説|記載|確認|公開|の記載)|の[^。？?]{0,60}?(?:記事|一覧表|記載|記述|情報欄))",
        text,
        re.I,
    ):
        hosts.add("ja.wikipedia.org" if lang == "日本語" else "en.wikipedia.org")
    if old := required_host(question):
        hosts.add(old)
    if len(hosts) > 1:
        raise ValueError("conflicting source instructions")
    return next(iter(hosts), None)


def _compact(text: str) -> str:
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


_UNITS = {
    "kg": ("mg", 1000000),
    "g": ("mg", 1000),
    "mg": ("mg", 1),
    "km": ("mm", 1000000),
    "m": ("mm", 1000),
    "cm": ("mm", 10),
    "mm": ("mm", 1),
    "l": ("ml", 1000),
    "ml": ("ml", 1),
    "時間": ("秒", 3600),
    "分": ("秒", 60),
    "秒": ("秒", 1),
}
_NUMBER = re.compile(r"([+-]?\d+(?:\.\d+)?)((?:km|cm|mm|m|kg|mg|g|ml|l)(?![a-z])|時間|分|秒|年度|年|%|円|度)?")


def _marks(text: str) -> tuple[object, ...]:
    s = (
        _compact(text)
        .replace("以内", "以下")
        .replace("に満たない", "未満")
        .replace("半数に達しない", "半数未満")
        .replace("半数", "50%")
    )
    quantities: list[tuple[str, Fraction]] = []
    end = -1
    for match in _NUMBER.finditer(s):
        unit, scale = _UNITS.get(match[2], (match[2] or "", 1))
        value = Fraction(match[1]) * scale
        if unit == "秒" and match.start() == end and quantities[-1][0] == "秒":
            value += quantities.pop()[1]
        quantities.append((unit, value))
        end = match.end()
    return (
        sorted(re.findall(r"以上|以下|超|未満|以前|以降|>=?|<=?|≥|≤", s)),
        sorted(quantities),
        bool(re.search(r"な[いく]|せず|不要|非対応|対象外|以外|除く|禁止", s)),
        sorted(
            re.findall(
                r"(?:日本語|英語)版|site:[a-z0-9.-]+|wikipedia|youtube|spotify|arxiv",
                s.replace("ウィキペディア", "wikipedia"),
            )
        ),
    )


def replacement(question: str, proposal: str, *, probability: float, threshold: float) -> bool:
    """Only for a replacement of the entire question. Keep the original on any failure."""
    if not (0 <= probability <= 1 and 0 < threshold < 1):
        raise ValueError("invalid equivalence score")
    return bool(
        question.strip() and proposal.strip() and probability >= threshold and _marks(question) == _marks(proposal)
    )


def targeted(
    request: Json, objective: str, subject: str, proposal: str, *, anchors: tuple[str, ...] = ()
) -> str | None:
    """Check a separately supplied residual objective and subject, never score against the whole question.

    The caller binds the subject and objective before proposing terms. This lexical screen cannot
    establish whether that binding or the resulting retrieval is semantically correct.
    """
    q = request["question"]
    host = source_host(q)
    if host != request["required_host"]:
        raise ValueError("source constraint changed")
    if not objective.strip() or not subject.strip() or _compact(subject) not in _compact(q):
        return None
    if request["missing_requirements"] and objective not in request["missing_requirements"]:
        return None
    term = unicodedata.normalize("NFKC", proposal).strip()
    sites = re.findall(r"(?i)site:\S+", term)
    if sites and (not host or sites != [f"site:{host}"] or sites[0] not in term.split()):
        return None
    if host and not sites:
        term = f"site:{host} {term}"
    body = term.replace(f"site:{host}", "") if host else term
    if not body.strip() or len(term) > 500 or re.search(r"https?://|site\s*:", body, re.I):
        return None
    years = re.findall(r"(?<!\d)\d{4}年度?", _compact(q))
    if any(not a.strip() or _compact(a) not in _compact(body) for a in (subject, objective, *anchors, *years)):
        return None
    if any(_compact(body) == _compact(re.sub(r"(?i)site:\S+", "", past)) for past in request["past_queries"]):
        return None
    # Do not introduce or silently remove explicit polarity or bounds.
    original, candidate, goal = _marks(q), _marks(body), _marks(objective)
    if original[2] and not candidate[2]:
        return None
    if candidate[0] != (original[0] or goal[0]):
        return None
    if candidate[2] and not (original[2] or goal[2]):
        return None
    return term
