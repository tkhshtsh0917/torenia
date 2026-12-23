"""One-step experiment. Seal decisions before obtaining any downstream evidence."""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Literal

from ..research.journal import Json, key
from .queries import _compact, _marks, source_host

INSTRUCTION = (
    "目的は原質問の全項目を指定出典の原文で裏付けて正しく答えること。追加の行動を一つ選ぶ。"
    "未確認の主張を事実とみなさない。既存の抜粋で足りない場合は同じ原文の補足、"
    "別の資料が必要なら残件の検索を検討し、いずれも有用でなければ保留する。"
)
ACTIONS = {
    "hold": "保留",
    "append": "既存の抜粋を残し、同じ原文の別の箇所を補足して再審査",
    "search": "残件に限り再検索",
}
Kind = Literal["single", "multi", "compare", "bridge", "unresolved"]


@dataclass(frozen=True)
class Goal:
    """A fact to seek. Bind the fields to the question before retrieval, without answer text."""

    subject: str
    attribute: str
    constraints: tuple[str, ...] = ()

    def query(self, question: str, past: list[str], *, proposal: str | None = None) -> str | None:
        fields = (self.subject, self.attribute, *self.constraints)
        if any(
            not x.strip() or _compact(x) not in _compact(question) or re.search(r"site\s*:|https?:|[\r\n]", x, re.I)
            for x in fields
        ):
            return None
        canonical = " ".join(fields)
        # Match the scoped objective. Unrelated subjects and their dates are not compulsory.
        term = canonical if proposal is None else proposal
        if not term.strip() or re.search(r"site\s*:|https?:|[\r\n]", term, re.I):
            return None
        # Bind numbers to individual fields before comparing units. A title ending in a
        # digit followed by a separate duration field is not itself a duration.
        if proposal is not None:
            remaining = _compact(term)
            converted = None
            quantity = r"\d+(?:\.\d+)?(?:kg|g|mg|km|cm|mm|m|ml|l|分|秒|時間)(?:以下|以上|未満|超)?"
            for item in sorted(fields, key=len, reverse=True):
                word = _compact(item)
                if word in remaining:
                    remaining = remaining.replace(word, "", 1)
                elif converted is None and item in self.constraints and re.fullmatch(quantity, word):
                    converted = word
                else:
                    return None
            if converted is None:
                if remaining:
                    return None
            elif not re.fullmatch(quantity, remaining) or _marks(converted) != _marks(remaining):
                return None
        if any(_compact(re.sub(r"(?i)site:\S+", "", x)) == _compact(term) for x in past):
            return None
        host = source_host(question)
        term = f"site:{host} {term}" if host else term
        return term if len(term) <= 500 else None


def menu(
    observed: Json, kind: Kind, goals: list[Goal], *, conflict: bool = False, fixed_url: str | None = None
) -> Json:
    """Use the first legal residual goal in question order. Keep local data out of choice prompts."""
    req = observed["request"]
    q = req["question"]
    if source_host(q) != req["required_host"] or kind not in ("single", "multi", "compare", "bridge", "unresolved"):
        raise ValueError("invalid source or decomposition")
    positions = [_compact(q).find(_compact(g.subject)) for g in goals]
    if positions != sorted(positions):
        raise ValueError("goals out of question order")
    ids: list[int] = []
    if not conflict:
        for c in req["failed"]:
            i = next(
                (
                    i
                    for i, r in enumerate(observed["rereads"])
                    if r["claim_number"] == c["number"] and (fixed_url is None or r["original"]["url"] == fixed_url)
                ),
                None,
            )
            if i is None:
                ids = []
                break
            ids.append(i)
    actions = ["hold"]
    if ids:
        actions.append("append")
    term = None
    if not conflict and fixed_url is None and kind != "unresolved":
        for g in goals:
            term = g.query(q, req["past_queries"])
            if term:
                actions.append("search")
                break
    rule = (
        "append" if ids and not req["missing_requirements"] and kind != "unresolved" else "search" if term else "hold"
    )
    state = dict(
        question=q,
        required_host=req["required_host"],
        past_queries=req["past_queries"],
        kind=kind,
        failed=req["failed"],
        reason=req["reason"],
        missing=req["missing_requirements"],
        evidence=[
            dict(number=d["number"], source=d["source"], title=d["title"], text=d["text"]) for d in req["evidence"]
        ],
    )
    return dict(
        actions=actions,
        rule=rule,
        query=term,
        rereads=ids,
        state=state,
        goals=[dict(asdict(g), constraints=list(g.constraints)) for g in goals],
    )


def choose(options: Json, score: Callable[[Json], list[float] | None], *, salt: str) -> Json:
    """A scorer returns None only for a length veto. No scoring errors are silently imputed."""
    order = sorted(options["actions"], key=lambda a: key([salt, options["state"]["question"], a]))
    votes = []
    if len(order) > 1:
        for names in [order, order[::-1]]:
            item = dict(
                state=options["state"],
                type="choice",
                instructions=INSTRUCTION,
                options=[
                    dict(label=str(i), description=ACTIONS[a] + (" " + options["query"] if a == "search" else ""))
                    for i, a in enumerate(names)
                ],
            )
            p = score(item)
            winner = None
            if p is not None:
                if len(p) != len(names) or not all(0 <= x <= 1 for x in p) or not math.isclose(sum(p), 1, abs_tol=1e-5):
                    raise ValueError("malformed choice probabilities")
                if p.count(max(p)) == 1:
                    winner = names[p.index(max(p))]
            votes.append(dict(order=names, input_hash=key(item), probabilities=p, winner=winner))
    reason = (
        "only"
        if not votes
        else "length"
        if any(v["probabilities"] is None for v in votes)
        else "tie"
        if any(not v["winner"] for v in votes)
        else "order"
        if votes[0]["winner"] != votes[1]["winner"]
        else "agreed"
    )
    action = votes[0]["winner"] if reason == "agreed" else options["rule"]
    return dict(action=action, reason=reason, votes=votes, menu_hash=key(options))


def sealed(options: Json, models: dict[str, Json]) -> Json:
    if set(models) != {"half", "untrained"} or any(
        v["menu_hash"] != key(options) or v["action"] not in options["actions"] for v in models.values()
    ):
        raise ValueError("mismatched choices")
    payload = dict(options=options, models=models)
    return dict(**payload, digest=key(payload))


def dispatch(packet: Json, run: Callable[[str], Json]) -> dict[str, Json]:
    """Run each distinct legal branch once. Execution failures propagate, never count as abstentions."""
    if sealed(packet["options"], packet["models"])["digest"] != packet["digest"]:
        raise ValueError("changed decision")
    return {a: run(a) for a in packet["options"]["actions"]}
