"""Compare two top-k sets for one question using partial, independent judgments."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from torenia.evaluation.review_budget import _id, _labels, _object, _scores
from torenia.relevance import records


@dataclass(frozen=True)
class Ranking:
    """Immutable result of snapshot(). Scope is shared by comparable rankings."""

    question_id: str
    model_id: str
    scope: str
    order: tuple[str, ...]


def snapshot(
    *,
    question_id: str,
    question: str,
    version: str,
    instruction: str,
    model_id: str,
    passages: Sequence[dict[str, Any]],
    hits: list[dict[str, Any]],
) -> Ranking:
    """Pair the complete output of relevance.rank with its exact inputs and labeling rule."""
    records(question, passages)
    scores = _scores(hits)
    if len(hits) != len(passages) or any(passages[h["original_rank"] - 1]["id"] != h["id"] for h in hits):
        raise ValueError("hits must match all passage IDs and their original positions")
    # Keep the tie order in the scope. Model IDs and scores can change between runs.
    source = [[p[k] for k in ("id", "source", "title", "text")] for p in passages]
    identity = ["torenia.ranking.v1", _id(question_id), question, _id(version), _id(instruction), source]
    scope = hashlib.sha256(json.dumps(identity, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    return Ranking(question_id, _id(model_id), scope, tuple(scores))


def compare(
    before: Ranking,
    after: Ranking,
    *,
    k: int,
    judgments: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return exact bounds and the next IDs to judge. Recompute from current labels after edits.

    Pass judgments as {"scope": before.scope, "labels": {"passage-id": 1, ...}}.
    A missing or null label is unknown. Complete means membership changes and the
    two zero-hit transitions are known, even if absolute hit counts are unknown.
    """
    if before.scope != after.scope or before.question_id != after.question_id:
        raise ValueError("rankings must share the question, version, instruction and ordered passages")
    if type(k) is not int or not 1 <= k <= len(before.order):
        raise ValueError("k must be an integer from 1 to the passage count")
    ids = set(before.order)
    if ids != set(after.order) or len(ids) != len(before.order) or len(ids) != len(after.order):
        raise ValueError("expected the same distinct IDs in both rankings")
    if judgments is None:
        judgments = {"scope": before.scope, "labels": {}}
    _object(judgments, "scope labels")
    if judgments["scope"] != before.scope:
        raise ValueError("judgments belong to a different scope")
    labels = _labels(judgments["labels"], before.order)

    old, new = set(before.order[:k]), set(after.order[:k])
    shared = old & new
    lost = sorted(i for i in old - new if labels[i] == 1)
    added = sorted(i for i in new - old if labels[i] == 1)
    unknown = {i for i in old | new if labels[i] is None}
    delta = len(added) - len(lost)

    def transition(source: set[str], target: set[str]) -> list[int]:
        # Losing the last hit requires a positive in source only and none anywhere in target.
        certain = any(labels[i] == 1 for i in source - target) and all(labels[i] == 0 for i in target)
        possible = any(labels[i] != 0 for i in source - target) and not any(labels[i] == 1 for i in target)
        return [int(certain), int(possible)]

    new_zero, rescued = transition(old, new), transition(new, old)
    needed = sorted(unknown - shared)
    if not needed and ([0, 1] in (new_zero, rescued)):
        # After the differences are known, one common positive rules out both transitions.
        needed = [next(i for i in before.order[:k] if i in unknown)]
    return {
        "question_id": before.question_id,
        "scope": before.scope,
        "k": k,
        "delta": [delta - len(unknown - new), delta + len(unknown - old)],
        "new_zero": new_zero,
        "rescued": rescued,
        "lost_ids": lost,
        "added_ids": added,
        "needed_ids": needed,
        "complete": not needed,
    }
