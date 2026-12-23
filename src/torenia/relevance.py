"""Rank retrieved passages for one Japanese question with the v0.2.0 relevance prompt."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

from torenia.evaluation.predict import Record

INSTRUCTION = "この一件に質問への答えの少なくとも一部が明記されているか。"
MAX_INPUT_TOKENS = 2048


def records(question: str, passages: Sequence[dict[str, Any]]) -> list[Record]:
    """Build one independent decision per passage. IDs stay outside the model input."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("provide a nonempty question")
    if not isinstance(passages, (list, tuple)) or not passages:
        raise ValueError("provide at least one passage")
    seen: set[str] = set()
    result = []
    for i, passage in enumerate(passages, 1):
        if not isinstance(passage, dict):
            raise ValueError(f"passage {i} must be an object")
        for name in ("id", "source", "title", "text"):
            value = passage.get(name)
            if not isinstance(value, str) or (name in ("id", "text") and not value.strip()):
                raise ValueError(f"invalid {name} in passage {i}")
        uid = passage["id"]
        if uid in seen:
            raise ValueError(f"duplicate passage ID {uid!r}")
        seen.add(uid)
        evidence = dict(number=1, source=passage["source"], title=passage["title"], text=passage["text"])
        state = dict(question=question, evidence=[evidence])
        options = [dict(label="false", description="いいえ"), dict(label="true", description="はい")]
        result.append(dict(id=uid, input=dict(type="noul", instructions=INSTRUCTION, options=options, state=state)))
    return result


def rank(
    question: str, passages: Sequence[dict[str, Any]], predict: Callable[[Record], float | list[float]]
) -> list[Record]:
    """Return every ID and its original 1-based position, in stable descending score order."""
    scored = []
    for i, record in enumerate(records(question, passages), 1):
        score = predict(record)
        if isinstance(score, (list, bool)) or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f"invalid relevance score for passage {i}")
        scored.append(dict(id=record["id"], original_rank=i, score=score))
    return sorted(scored, key=lambda row: row["score"], reverse=True)
