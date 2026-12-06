"""The form check of a wording, and the sheet a person reads to check its meaning."""

from __future__ import annotations

import json
import re
import unicodedata
from typing import Any

from .spec import LIMITS, PLACEHOLDER, SPEC, Issue, Variant


def check(variant: dict[str, str], question: str, spec: str = "base") -> list[Issue]:
    """Form only: field lengths, the placeholder, and nothing concrete that the spec does not hold."""
    issues: list[Issue] = []
    text = variant["instructions"]

    shortest, longest = LIMITS[spec]
    if not shortest <= len(text) <= longest:
        issues.append(("instructions", "length", len(text)))
    for side in ("true", "false"):
        if not 8 <= len(variant[side]) <= 180:
            issues.append((side, "length", len(variant[side])))

    if text.count(PLACEHOLDER) != (question == "requirement"):
        issues.append(("instructions", "placeholder", text.count(PLACEHOLDER)))

    joined = unicodedata.normalize("NFKC", text.replace(PLACEHOLDER, "") + variant["true"] + variant["false"])
    # Digits the spec itself uses (「1点」 in the requirement question) are allowed; any other digit is not.
    allowed = set(re.findall(r"\d", "".join(v for (q, _), v in SPEC.items() if q == question)))
    if bad := [c for c in re.findall(r"\d|[{}]", joined) if c not in allowed]:
        issues.append(("any", "digit or brace", bad[0]))

    return issues


def collect(
    raw: str,
    question: str,
    polarity: str,
    tag: str,
    seen: set[str],
    provenance: dict[str, Any],
    spec: str = "base",
) -> tuple[list[Variant], list[dict[str, Any]]]:
    """Parse one model answer into accepted rows and rejected variants.

    `seen` holds the instructions accepted so far, without whitespace, and is extended in place.
    """
    rows: list[Variant] = []
    rejected: list[dict[str, Any]] = []

    for v in json.loads(raw)["variants"]:
        key = re.sub(r"\s", "", v["instructions"])

        issues = check(v, question, spec)
        if key in seen:
            issues.append(("instructions", "duplicate", ""))
        if issues:
            rejected.append(dict(v, issues=issues))
            continue

        seen.add(key)
        rows.append(
            dict(
                id=f"{tag}-{question}-{polarity}-{len(seen):03d}",
                question=question,
                polarity=polarity,
                instructions=v["instructions"],
                criteria={"false": v["false"], "true": v["true"]},
                provenance=provenance,
            )
        )

    return rows, rejected


def review(rows: list[Variant]) -> str:
    """A Markdown sheet for the maintainer to check that each wording keeps the meaning."""
    lines = [
        "# 指示文の確認",
        "",
        "生成役が書いた指示文です。「伝える内容」（`torenia.synth.instructions` の `SPEC`）と意味が変わっていないかを確かめ、",
        "変わっているものは出力のjsonlから行ごと消してください。",
        "",
    ]
    for r in rows:
        lines += [
            f"## {r['id']}",
            "",
            f"- 指示文：{r['instructions']}",
            f"- true：{r['criteria']['true']}",
            f"- false：{r['criteria']['false']}",
            "",
        ]

    return "\n".join(lines)
