"""Select up to two passages for review against two caller-supplied requirements."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import TypedDict

from torenia.evaluation.predict import Record
from torenia.relevance import records


class Candidate(TypedDict):
    id: str
    original_rank: int
    duplicate_ids: list[str]
    scores: tuple[float, float]


class Selection(TypedDict):
    requirements: tuple[str, str]
    leaders: tuple[str | None, str | None]
    selected: list[str]
    candidates: list[Candidate]


def select(
    requirements: Sequence[str],
    passages: Sequence[Record],
    predict: Callable[[Record], float | list[float]],
) -> Selection:
    """Reserve the top passage per requirement and fill a shared slot by summed score.

    Both score columns and leaders follow requirement order. Exact repeats of the
    same source, title and text share the first ID. Ties follow input order.
    Scores guide inspection only. Even a top passage may contain no answer.
    """
    if (
        not isinstance(requirements, (list, tuple))
        or len(requirements) != 2
        or any(not isinstance(q, str) or not q.strip() for q in requirements)
        or requirements[0].strip() == requirements[1].strip()
    ):
        raise ValueError("provide two distinct nonempty requirements")
    needs = requirements[0], requirements[1]
    if not isinstance(passages, (list, tuple)):
        raise ValueError("provide a sequence of passages")
    if not passages:
        return Selection(requirements=needs, leaders=(None, None), selected=[], candidates=[])

    # Validate all IDs before collapsing identical evidence or invoking the model.
    first = records(needs[0], passages)
    positions: dict[tuple[str, str, str], int] = {}
    aliases: dict[int, list[str]] = {}
    for i, doc in enumerate(passages):
        identity = doc["source"], doc["title"], doc["text"]
        if identity in positions:
            aliases[positions[identity]].append(doc["id"])
        else:
            positions[identity] = i
            aliases[i] = []

    def score(record: Record) -> float:
        value = predict(record)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0 <= value <= 1
        ):
            raise ValueError(f"invalid relevance score for {record['id']!r}")
        return float(value)

    indices = list(aliases)
    second = records(needs[1], [passages[i] for i in indices])
    left = [score(first[i]) for i in indices]
    right = [score(r) for r in second]
    candidates = [
        Candidate(id=passages[i]["id"], original_rank=i + 1, duplicate_ids=aliases[i], scores=(a, b))
        for i, a, b in zip(indices, left, right, strict=True)
    ]
    a_id = candidates[left.index(max(left))]["id"]
    b_id = candidates[right.index(max(right))]["id"]
    chosen = [a_id]
    if b_id != a_id:
        chosen.append(b_id)
    elif len(candidates) > 1:
        remaining = (c for c in candidates if c["id"] != a_id)
        chosen.append(max(remaining, key=lambda c: sum(c["scores"]))["id"])
    return Selection(requirements=needs, leaders=(a_id, b_id), selected=chosen, candidates=candidates)
