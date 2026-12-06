"""The setting with its twin, marked with the square they form."""

from __future__ import annotations

import copy
import random

from torenia.synth.settings import Setting, question_style

from .edits import named, swapped
from .options import heads, options

NAMED_WEIGHT = 2.0
"""How much more often than one swap a bridge gets the twin that names B."""


def twinned(setting: Setting) -> list[Setting]:
    """The setting with its twin, both marked with the square they form; or the setting alone."""
    found = options(setting) if setting["kind"] != "compare" else []
    if not found:
        return [setting]

    own = random.Random(f"{setting['seed']}|v3-twin")
    kind, rid, answer, asked = own.choices(found, [NAMED_WEIGHT if k == "named" else 1.0 for k, *_ in found])[0]

    head = heads(setting)
    # Pieces that answer neither question and settle or open no conflict: they may stand in both sets of evidence.
    pool = [s for s, f in head.items() if f["role"] in ("near_miss", "irrelevant") and s != asked]

    twin = copy.deepcopy(setting)
    twin["id"], twin["twin_of"] = f"{setting['id']}~t", setting["id"]
    new = {f["id"]: f for f in twin["facts"]}
    was, now = new[head[answer]["id"]], new[head[asked]["id"]]
    if kind == "swap":
        swapped(twin, rid, was, now)
    else:
        named(twin, was)

    if "question_style" in setting:
        twin["question_style"] = question_style(f"{setting['seed']}|twin", twin["kind"])

    first = dict(setting, square=dict(kind=kind, answer=answer, other=asked, pool=pool))
    twin["square"] = dict(kind=kind, answer=asked, other=answer, pool=pool)

    return [first, twin]
