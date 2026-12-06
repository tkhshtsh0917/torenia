"""The tables of words as one value, its hash, and the maintainer's approval of it."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from torenia.synth import settings as S

APPROVAL = Path(__file__).parents[1] / "vocabulary.approved.json"


def tables() -> dict[str, Any]:
    """Every table whose words can reach the text of the data. The approval is bound to their hash."""
    domains = {}
    for name, spec in S.DOMAINS.items():
        attributes = [dict(name=a[0], kind=a[1], spec=a[2], qualifiers=a[3], near_misses=a[4]) for a in spec["attrs"]]
        domains[name] = dict(types=spec["types"], attributes=attributes)

    return dict(
        domains=domains,
        default_domains=list(S.CLASSIC),
        relations={d: [list(r) for r in v] for d, v in S.RELATIONS.items()},
        company_types=S.COMPANY,
        attribute_aliases=S.ATTRIBUTE_ALIASES,
        qualifier_aliases=S.QUALIFIER_ALIASES,
        reference_words=S.REFERENCE,
        name_first=S.FIRST,
        name_second=S.SECOND,
        real_places=sorted(S.REAL),
        towns=S.TOWNS,
        venues=S.VENUES,
        place_formats=S.PLACE_FORMATS,
        series=S.SERIES,
        styles=S.STYLES,
        article_styles=S.ARTICLE_STYLES,
        sites=S.SITES,
        people={
            d: dict(name=a[0], kind=a[1], spec=a[2], qualifiers=a[3], near_misses=a[4]) for d, a in S.PEOPLE.items()
        },
        given_names=S.GIVEN,
        related=S.RELATED,
        hosts=S.HOSTS,
        readings=S.READINGS,
        question_styles=[list(q) for q in S.QUESTION_STYLES],
        compare_style=S.COMPARE_STYLE,
        boilerplate=S.BOILERPLATE,
        encyclopedia_host=S.ENCYCLOPEDIA_HOST,
        dates_before=sorted(S.BEFORE),
        dates_after=sorted(S.AFTER),
    )


def digest() -> str:
    """The hash of the tables."""
    return hashlib.sha256(json.dumps(tables(), ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def approved() -> dict[str, str] | None:
    """The approval record when it matches the current tables, else None."""
    if not APPROVAL.exists():
        return None

    record: dict[str, str] = json.loads(APPROVAL.read_text(encoding="utf-8"))
    return record if record["sha256"] == digest() else None
