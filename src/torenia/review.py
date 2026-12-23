"""Prioritize claims for human review against one supplied source per claim (preview)."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from torenia.evaluation.predict import Record

INSTRUCTION = (
    "原文の抜粋だけで、主張全体が裏付けられるか。質問の出典指定、対象、時点、単位を守り、"
    "明白な換算や計算は認める。別の条件の記述や単なる記載なしは反証にしない。"
)


def records(items: Sequence[Record]) -> list[Record]:
    """Validate a batch before scoring. Each claim has its own question and one source."""
    if not isinstance(items, (list, tuple)) or not items:
        raise ValueError("provide at least one claim")
    seen: set[str] = set()
    result = []
    for i, item in enumerate(items, 1):
        if not isinstance(item, dict):
            raise ValueError(f"claim {i} must be an object")
        for name in ("id", "question", "claim", "source"):
            value = item.get(name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"missing or invalid {name} in claim {i}")
        uid = item["id"]
        if uid in seen:
            raise ValueError(f"duplicate claim ID {uid!r}")
        seen.add(uid)
        options = [
            dict(label="support", description="根拠から主張が成立する"),
            dict(label="refute", description="同じ対象と条件について主張と両立しない事実がある"),
            dict(label="unknown", description="いずれも断定できない"),
        ]
        excerpts = item.get("excerpts")
        if (
            not isinstance(excerpts, list)
            or not 1 <= len(excerpts) <= 2
            or any(not isinstance(text, str) or not text.strip() for text in excerpts)
        ):
            raise ValueError(f"expected one or two excerpts for claim {i}")
        evidence = [dict(number=n, source=item["source"], text=text) for n, text in enumerate(excerpts, 1)]
        state = dict(claim=item["claim"], evidence=evidence, question=item["question"])
        result.append(dict(id=uid, input=dict(type="choice", instructions=INSTRUCTION, options=options, state=state)))
    return result


def prioritize(items: Sequence[Record], predict: Callable[[Record], float | list[float]]) -> list[Record]:
    """Return all claims, weakest support first. Preserve input order on ties."""
    result = []
    for i, record in enumerate(records(items), 1):
        scores = predict(record)
        if (
            not isinstance(scores, list)
            or len(scores) != 3
            or any(type(p) not in (float, int) or not 0 <= p <= 1 for p in scores)
            or not math.isclose(sum(scores), 1, abs_tol=1e-5)
        ):
            raise ValueError(f"invalid choice scores for claim {i}")
        result.append(dict(id=record["id"], original_rank=i, support_score=scores[0]))
    return sorted(result, key=lambda row: row["support_score"])
