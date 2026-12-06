"""The two states of a pair, and the square a setting forms with its twin."""

from __future__ import annotations

import random
from collections.abc import Iterator
from typing import Any

from torenia.synth.settings import Setting

from .shapes import FORMS, SIZES, WHOLE, Role

States = Iterator[tuple[str, list[Any]]]


def pair_states(
    name: str, yes: list[str], no: list[str], role: dict[str, Role], ok: set[str], own: random.Random
) -> States:
    """The sufficient and the insufficient state of one edit, with the same pieces in the same places."""
    pool = fillers(yes, no, role, ok)
    rest, answer, miss = yes[:-1], yes[-1], no[-1]

    # Where the near miss stands. If it were shown only where the answer is missing, its words alone
    # (別館, 受付会場) would tell the label without the question. So it is as often beside the answer,
    # in the sufficient state only, as it is in the insufficient state only.
    forms = [f for f, need in (("swap", 0), ("both", 1), ("beside", 2)) if len(pool) >= need]
    if name == "variant":
        forms = ["swap"]  # the flipping value beside the answer would leave the sufficient state unsettled
    form = own.choices(forms, [FORMS[f] for f in forms])[0]

    extra = stand_ins(pool, role[answer], role, own)[: {"swap": 0, "both": 1, "beside": 2}[form]]
    pool = [s for s in pool if s not in extra]
    yes, no = {
        "swap": (rest + [answer], rest + [miss]),
        "both": (rest + [answer, miss], rest + extra + [miss]),
        "beside": (rest + [answer, miss], rest + extra),
    }[form]

    sizes = [(n, w) for n, w in SIZES if len(yes) <= n <= len(yes) + len(pool)] or [(len(yes), 1.0)]
    size = own.choices([n for n, _ in sizes], [w for _, w in sizes])[0]
    fill = own.sample(pool, size - len(yes))

    order = list(range(size))
    own.shuffle(order)
    yield f"pair_{name}_{form}_yes", [(yes + fill)[i] for i in order]
    yield f"pair_{name}_{form}_no", [(no + fill)[i] for i in order]


def fillers(yes: list[str], no: list[str], role: dict[str, Role], ok: set[str]) -> list[str]:
    """Pieces beside the point, the same in both states.

    A support, a correction or a conflict would change a label, so only near misses and unrelated facts are
    used. 「AはCを上回る」 beside C's own value settles 「AとBのどちらが…」 whenever C lies between the two
    (A > C >= B). So the statement about the sibling C is never a filler, and where it is the near miss of the
    pair, C's value is not shown (otherwise some states built as insufficient could be answered).
    """
    pool = [s for s in role if s in ok and s not in yes + no and role[s][0] in ("near_miss", "irrelevant")]
    about_sibling = any(role[s][2] == "comparison_entity" for s in yes + no)
    return [s for s in pool if role[s][2] != "comparison_entity" and not (about_sibling and role[s][2] == "entity")]


def stand_ins(pool: list[str], wanted: Role, role: dict[str, Role], own: random.Random) -> list[str]:
    """The pool, the pieces most like the answer first.

    What stands in for the answer should look like one, or the insufficient state would be the one that
    speaks of other things: first the other near misses of the same requirement (they repeat the asked
    attribute, as the answer does), then the pieces about the same entity, then the rest.
    """
    rank = {
        s: 0 if role[s][0] == "near_miss" and role[s][1] is not None and role[s][1] == wanted[1]
        else 1 if role[s][3] == wanted[3]
        else 2
        for s in pool
    }  # fmt: skip
    return sorted(own.sample(pool, len(pool)), key=rank.__getitem__)


def square_states(setting: Setting, role: dict[str, Role], ok: set[str], base: list[str]) -> States:
    """The square a setting forms with its twin: the same two sets of evidence under both questions, with
    opposite labels. Both settings draw from the same stream."""
    square = setting["square"]
    shared = random.Random(f"{setting['seed']}|square")
    whole = (
        role[square["answer"]][0] in WHOLE
        or role[square["other"]][0] == "near_miss"
        and role[square["other"]][2] == "descriptor"
    )
    rest = [] if whole else [s for s in base if s != square["answer"]]
    sizes = [(n, w) for n, w in SIZES if len(rest) + 1 <= n <= len(rest) + 1 + len(square["pool"])]
    size = shared.choices([n for n, _ in sizes], [w for _, w in sizes])[0]
    fill = shared.sample(square["pool"], size - len(rest) - 1)
    order = list(range(size))
    shared.shuffle(order)

    if set(rest + fill + [square["answer"], square["other"]]) <= ok:
        yield "square_yes", [(rest + [square["answer"]] + fill)[i] for i in order]
        yield "square_no", [(rest + [square["other"]] + fill)[i] for i in order]


def document_square(setting: Setting, ok: set[str]) -> States:
    """A long article without the paragraph the twin asks, or without the one this question asks.

    An article without a twin has no states here: in states by kind, it gave the label away by length.
    """
    doc, square = setting["documents"][0], setting.get("square")
    kept = [p for p in doc["paragraphs"] if p in ok]
    if square and {doc["id"], *doc["paragraphs"]} <= ok:
        yield "square_yes", [(doc["id"], [p for p in kept if p != square["other"]])]
        yield "square_no", [(doc["id"], [p for p in kept if p != square["answer"]])]
