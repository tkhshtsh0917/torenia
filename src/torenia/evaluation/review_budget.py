"""Experimental review scheduling for a fixed batch of ranked passages.

Inspect each question in one visit. Move slots only after a reviewer confirms
at least one relevant passage in the proposed shorter prefix. Scores determine
the proposal, never a label. Store the event log privately alongside the inputs.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Literal

Key = tuple[str, str]
Verdict = Literal["relevant", "irrelevant", "unsure"]


@dataclass(frozen=True)
class Ranking:
    """One output of relevance.rank. Include model revision and format in model_id."""

    question_id: str
    model_id: str
    instruction: str
    hits: Sequence[Mapping[str, Any]]


@dataclass(frozen=True)
class Event:
    question_id: str
    passage_id: str
    verdict: Verdict
    # Corrections reference the last event for this pair, numbered from one.
    revises: int | None = None


@dataclass(frozen=True)
class _Question:
    ids: tuple[str, ...]
    baseline: int
    proposed: int


def _identifier(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expected a nonempty identifier or instruction")
    return value


def _prepare(
    batch_id: str, rankings: Sequence[Ranking], save_half: bool
) -> tuple[str, dict[str, _Question], tuple[Key, ...]]:
    if not rankings or type(save_half) is not bool:
        raise ValueError("expected rankings and a boolean save_half")
    batch_id = _identifier(batch_id)
    model = _identifier(rankings[0].model_id)
    instruction = _identifier(rankings[0].instruction)
    inputs: dict[str, list[tuple[float, int, str]]] = {}
    for ranking in rankings:
        q = _identifier(ranking.question_id)
        if ranking.model_id != model or ranking.instruction != instruction:
            raise ValueError("batch mixes models or instructions")
        if q in inputs or not ranking.hits:
            raise ValueError("expected distinct questions with nonempty rankings")
        rows = inputs[q] = []
        for hit in ranking.hits:
            uid = _identifier(hit.get("id"))
            raw = hit.get("score")
            pos = hit.get("original_rank")
            if (
                type(pos) is not int
                or not isinstance(raw, (float, int))
                or isinstance(raw, bool)
                or not math.isfinite(raw)
            ):
                raise ValueError("invalid original rank or score")
            rows.append((-float(raw), pos, uid))
        rows.sort()
        if len({row[2] for row in rows}) != len(rows) or sorted(row[1] for row in rows) != list(
            range(1, len(rows) + 1)
        ):
            raise ValueError("duplicate passage or original ranks are not a permutation")

    # Ties within a question follow original rank. Cross-question ties use question ID.
    payload = json.dumps(
        ["review-v1", batch_id, model, instruction, save_half, inputs], sort_keys=True, allow_nan=False
    )
    digest = hashlib.sha256(payload.encode()).hexdigest()
    baseline = {q: (len(rows) + 1) // 2 for q, rows in inputs.items()}
    counts = {q: (len(rows) + 3) // 4 for q, rows in inputs.items()}
    remaining = sum(baseline.values()) - sum(counts.values())
    optional = sorted(
        (score, q, i, uid) for q, rows in inputs.items() for i, (score, _, uid) in enumerate(rows) if i >= counts[q]
    )
    extras = []
    for _, q, i, uid in optional[:remaining]:
        counts[q] += 1
        if i >= baseline[q]:
            extras.append((q, uid))
    groups = {q: _Question(tuple(row[2] for row in inputs[q]), baseline[q], counts[q]) for q in sorted(inputs)}
    return digest, groups, tuple(extras)


def _checksum(events: list[dict[str, Any]]) -> str:
    # Detect accidental edits or truncation. The log is not authenticated.
    return hashlib.sha256(json.dumps(events, sort_keys=True).encode()).hexdigest()


class ReviewSession:
    """Offer only the next pair of IDs. Keep all scores and decisions outside the review UI.

    Save the original rankings with stable content IDs. Persist snapshot() after
    each event, then resume with the identical inputs. A correction may reopen a
    question. Always check unfunded before treating an exhausted batch as complete.
    """

    def __init__(self, batch_id: str, rankings: Sequence[Ranking], *, save_half: bool = False) -> None:
        self._digest, self._groups, self._extras = _prepare(batch_id, rankings, save_half)
        self._budget = sum(g.baseline for g in self._groups.values())
        self._save_half = save_half
        self._events: list[Event] = []
        self._last: dict[Key, int] = {}
        self._pending = self._schedule()
        self._next = next(self._pending, None)

    @property
    def budget(self) -> int:
        return self._budget

    @property
    def reviewed(self) -> int:
        return len(self._last)

    @property
    def next_pair(self) -> Key | None:
        return self._next if self.reviewed < self.budget else None

    @property
    def unfunded(self) -> tuple[Key, ...]:
        """Outstanding baseline pairs if a correction exhausted the original budget."""
        return tuple(self._schedule()) if self.reviewed == self.budget else ()

    def _schedule(self) -> Iterator[Key]:
        freed = 0
        for q, g in self._groups.items():
            if g.proposed >= g.baseline:
                continue
            prefix = [(q, uid) for uid in g.ids[: g.proposed]]
            rest = [(q, uid) for uid in g.ids[g.proposed : g.baseline]]
            for pair in prefix:
                if pair not in self._last:
                    yield pair
            # Once an extension starts, keep it even if a later edit confirms a hit.
            if not any(pair in self._last for pair in rest) and any(
                self._events[self._last[pair] - 1].verdict == "relevant" for pair in prefix
            ):
                freed += len(rest)
            else:
                for pair in rest:
                    if pair not in self._last:
                        yield pair

        # Already reviewed extras consume slots even after a correction.
        available = [pair for pair in self._extras if pair not in self._last]
        spent = len(self._extras) - len(available)
        limit = freed // 2 if self._save_half else freed
        more = Counter(q for q, _ in available[: max(0, limit - spent)])
        for q, g in self._groups.items():
            if g.proposed < g.baseline:
                continue
            pending = [uid for uid in g.ids[: g.baseline] if (q, uid) not in self._last]
            bonus = [uid for uid in g.ids[g.baseline : g.proposed] if (q, uid) not in self._last]
            for uid in pending + bonus[: more[q]]:
                yield q, uid

    def record(self, event: Event) -> None:
        """Reject duplicate, out-of-order, and stale events before changing state."""
        key = (_identifier(event.question_id), _identifier(event.passage_id))
        if event.verdict not in ("relevant", "irrelevant", "unsure"):
            raise ValueError("invalid verdict")
        if event.revises is None:
            if key != self.next_pair or key in self._last:
                raise ValueError("expected the next unreviewed pair")
        elif type(event.revises) is not int or self._last.get(key) != event.revises:
            raise ValueError("expected the current event number for a correction")
        self._events.append(event)
        self._last[key] = len(self._events)
        if event.revises is not None:
            self._pending = self._schedule()
        self._next = next(self._pending, None)

    def audit(self) -> dict[str, Any]:
        """Private view. Unused capacity includes slots that may never be assigned."""
        return {
            "budget": self.budget,
            "unused": self.budget - self.reviewed,
            "unfunded": self.unfunded,
            "questions": {
                q: {
                    "baseline": g.baseline,
                    "proposed": g.proposed,
                    "ranked": g.ids,
                    "latest": {
                        uid: (i, self._events[i - 1].verdict)
                        for uid in g.ids
                        if (i := self._last.get((q, uid))) is not None
                    },
                }
                for q, g in self._groups.items()
            },
        }

    def snapshot(self) -> dict[str, Any]:
        """Serializable log bound to the batch, candidate IDs, scores and policy."""
        events = [asdict(e) for e in self._events]
        return {"digest": self._digest, "events": events, "checksum": _checksum(events)}

    @classmethod
    def resume(
        cls, batch_id: str, rankings: Sequence[Ranking], log: Mapping[str, Any], *, save_half: bool = False
    ) -> ReviewSession:
        session = cls(batch_id, rankings, save_half=save_half)
        if log.get("digest") != session._digest or not isinstance(log.get("events"), list):
            raise ValueError("review log does not match the batch")
        if log.get("checksum") != _checksum(log["events"]):
            raise ValueError("corrupt event log")
        for event in log["events"]:
            session.record(Event(**event))
        return session
