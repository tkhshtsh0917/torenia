"""Blinded tasks with independent document and set decisions. No provider dependency."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from ..research.journal import Json, key
from ..research.loop import state

Reviewer = Callable[[Json], Json]


@dataclass(frozen=True)
class Packet:
    """Keep the input binding local. Send only payload to the reviewer."""

    task: str
    payload: Json
    positions: tuple[int, ...]

    @property
    def token(self) -> str:
        return key([self.task, self.payload])

    def prompt(self) -> Json:
        # Copies prevent the reviewer from mutating later requests.
        from copy import deepcopy

        return dict(task=self.task, **deepcopy(self.payload))


def packets(
    question: str, docs: list[Json], *, seed: str, parts: Sequence[str] = (), claim: str = "", sentence: str = ""
) -> list[Packet]:
    """One request per card, subquestion/card, set, or claim. Never include ranks, answers or other votes."""
    if not question.strip() or not seed or not docs or bool(claim.strip()) != bool(sentence.strip()):
        raise ValueError("empty review input or incomplete claim")
    if any(not p.strip() for p in parts) or len(set(parts)) != len(parts):
        raise ValueError("invalid parts")

    def clean(d: Json) -> Json:
        return {k: d[k] for k in ("title", "source", "text")}

    clean_docs = [clean(d) for d in docs]
    if len({key(d) for d in clean_docs}) != len(docs) or any(not d["text"].strip() for d in clean_docs):
        raise ValueError("duplicate or empty card")
    order = tuple(sorted(range(len(docs)), key=lambda i: key([seed, question, clean_docs[i]])))
    batch = [Packet("sufficient", state(question, [clean_docs[i] for i in order]), order)]
    for i, d in enumerate(clean_docs):
        batch.append(Packet("usefulness", state(question, [d]), (i,)))
        batch.extend(Packet("part", state(p, [d]), (i,)) for p in parts)
    if sentence:
        if not any(sentence in d["text"] for d in docs):
            raise ValueError("sentence absent from cards")
        batch.append(Packet("verification", dict(claim=claim, evidence=[dict(number=1, text=sentence)]), ()))
    return sorted(batch, key=lambda p: key([seed, p.token]))


def validate(packet: Packet, vote: Json) -> None:
    if set(vote) != {"value", "quotes", "reason"} or not isinstance(vote["reason"], str) or not vote["reason"].strip():
        raise ValueError("review needs a verdict, evidence and a reason")
    v = vote["value"]
    if packet.task == "usefulness":
        valid = type(v) is int and v in range(4)
        needs = valid and v >= 2
    elif packet.task == "verification":
        valid = v in ("support", "refute", "unknown")
        needs = v != "unknown"
    elif packet.task in ("sufficient", "part"):
        valid = type(v) is bool
        needs = v is True
    else:
        raise ValueError("unknown task")
    quotes = vote["quotes"]
    if not valid or not isinstance(quotes, list) or (needs and not quotes):
        raise ValueError("invalid verdict or missing evidence")
    for row in quotes:
        if not isinstance(row, dict) or set(row) != {"number", "text"}:
            raise ValueError("invalid quote")
        number, text = row["number"], row["text"]
        evidence = packet.payload["evidence"]
        if (
            type(number) is not int
            or not 1 <= number <= len(evidence)
            or not isinstance(text, str)
            or not text.strip()
            or text not in evidence[number - 1]["text"]
        ):
            raise ValueError("quote is not in the specified card")


def resolve(packet: Packet, reviewers: Sequence[Reviewer]) -> Json:
    """The adjudicator sees the original request only. Never splice fields across reviews."""
    if len(reviewers) != 3 or len({id(r) for r in reviewers}) != 3:
        raise ValueError("provide two reviewers and a separate adjudicator")
    votes = []
    for review in reviewers:
        v = review(packet.prompt())
        validate(packet, v)
        votes.append(v)
        if len(votes) == 2 and votes[0]["value"] == votes[1]["value"]:
            break
    return dict(token=packet.token, votes=votes, decision=votes[-1], adjudicated=len(votes) == 3)


def conflicts(sufficient: bool, grades: list[int], parts: list[list[bool]] | None = None) -> list[str]:
    """Return flags for further review, never substitute a label or silently remove a case."""
    if type(sufficient) is not bool or not grades or any(type(g) is not int or g not in range(4) for g in grades):
        raise ValueError("invalid label")
    flags = []
    if not sufficient and 3 in grades:
        flags.append("complete_card_in_incomplete_set")
    if sufficient and max(grades) < 2:
        flags.append("no_answer_bearing_card")
    if parts is not None:
        if (
            len(parts) != len(grades)
            or not parts[0]
            or any(len(row) != len(parts[0]) or any(type(x) is not bool for x in row) for row in parts)
        ):
            raise ValueError("invalid coverage matrix")
        if any(g == 3 and not all(row) for g, row in zip(grades, parts, strict=True)):
            flags.append("complete_card_missing_part")
        if sufficient != all(any(col) for col in zip(*parts, strict=True)):
            flags.append("part_set_disagreement")
    return flags
