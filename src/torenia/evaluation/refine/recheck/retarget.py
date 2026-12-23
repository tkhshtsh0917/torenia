"""Rebuild a missing target from pre-bound goals, without using any proposed answer as a query."""

from __future__ import annotations

import re
from dataclasses import dataclass

from ...research.journal import Json
from ..branch import Goal, Kind, menu
from ..queries import _compact


@dataclass(frozen=True)
class Residual:
    indices: tuple[int, ...] = ()  # 1-based relative to the original goals
    unclear: bool = False
    conflict: bool = False


def _matches(text: str, goals: list[Goal]) -> list[int]:
    """Match distinguishing fields only. A shared subject or attribute cannot resolve a tie."""
    text = _compact(text)
    fields = [{_compact(s) for s in (g.subject, g.attribute, *g.constraints)} for g in goals]
    hits = []
    for i, words in enumerate(fields):
        unique = words.difference(*(v for j, v in enumerate(fields) if j != i))
        if any(
            word in text
            and not any(word in other and other in text for group in fields for other in group if other != word)
            for word in unique
        ):
            hits.append(i + 1)
    return hits


def retarget(
    observed: Json,
    kind: Kind,
    goals: list[Goal],
    residual: Residual,
    *,
    fixed_url: str | None = None,
    draft: Json | None = None,
) -> Json:
    """Preserve an explicit residual. Fall back to missing requirements, then failed claims.

    Never infer a relation from a selected source or a future branch. If all targets are
    unverified and no decomposition exists, try the first in question order.
    """
    req = observed["request"]
    q = req["question"]
    if not goals or any(not g.query(q, []) for g in goals) or len(set(goals)) != len(goals):
        raise ValueError("missing or unbound goals")
    if any(type(i) is not int or i < 1 or i > len(goals) for i in residual.indices):
        raise ValueError("invalid target")
    if type(residual.conflict) is not bool or type(residual.unclear) is not bool:
        raise ValueError("invalid residual state")
    if any(
        re.search(r"(?:site|https?):", _compact(x)) or len(x.splitlines()) > 1
        for g in goals
        for x in (g.subject, g.attribute, *g.constraints)
    ):
        raise ValueError("unsafe goal")
    # Validate the original ordering even if we later select just one goal.
    menu(observed, kind, goals, conflict=True)
    indices = sorted(set(residual.indices))
    reason = "explicit"
    history = req["past_queries"]
    draft = draft or {}
    claims, verdict = draft.get("claims", []), draft.get("verdict", {})
    support = draft.get("originals", {}).get("supported", [False] * len(claims))
    covered: set[int] = set()
    failed = [f["claim"] for f in req["failed"]]
    for n, (claim, ok) in enumerate(zip(claims, support, strict=True), 1):
        text = claim["text"]
        if ok is True:
            hits = _matches(text, goals)
            # The winner of a comparison is not a witness for its date or quantity.
            relation = re.search(
                r"ほうが|方が|よりも?|先に|先で|早い|遅い|速い|長い|短い|高い|低い|多い|少ない|軽い|重い|年長|同じ",
                text,
            )
            if len(hits) == 1 and (kind != "compare" or not relation):
                covered.add(hits[0])
        elif verdict.get(f"claim{n}") == "不足" or "originals" in draft:
            failed.append(text)
    blocked = (
        residual.conflict
        or "反証" in verdict.values()
        or req["reason"] == "source_mismatch"
        or any(s["status"] == "source_mismatch" for f in req["failed"] for s in f.get("sources", []))
    )
    if blocked or kind == "unresolved" or residual.unclear or fixed_url is not None:
        indices = []
        reason = "blocked" if blocked else "fixed" if fixed_url is not None else "unclear"
    elif not indices:
        reason = "unresolved"
        if len(goals) == 1:
            indices, reason = [1], "single"
        else:
            for name, texts in [
                ("missing", req["missing_requirements"]),
                ("failed", failed),
            ]:
                for text in texts:
                    matches = _matches(text, goals)
                    if len(matches) == 1 and matches[0] not in covered:
                        indices, reason = matches, name
                        break
                if indices:
                    break
            if (
                not indices
                and not failed
                and not req["missing_requirements"]
                and req["reason"] in {"no_split", "no_eligible", "low_covered"}
            ):
                indices, reason = [i for i in range(1, len(goals) + 1) if i not in covered], "unverified"
    targets = [goals[i - 1] for i in indices]
    choices = menu(observed, kind, targets, conflict=blocked, fixed_url=fixed_url)
    query = choices["query"]
    target = next((i for i in indices if query and goals[i - 1].query(q, history) == query), None)
    if indices and not query:
        reason = "repeated"
    return dict(options=choices, target=target, reason=reason)
