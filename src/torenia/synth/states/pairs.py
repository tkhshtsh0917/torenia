"""States in pairs of the same size that differ in one piece and in the label (the `pairs` policy)."""

from __future__ import annotations

import random
from collections.abc import Iterator
from typing import Any

from torenia.synth.settings import Setting

from .edits import candidates, drawn
from .labels import clean_snippets, roles, same_year
from .layout import document_square, pair_states, square_states
from .pieces import Pieces
from .shapes import ALONE


def paired(setting: Setting, record: dict[str, Any], rng: random.Random) -> Iterator[tuple[str, list[Any]]]:
    """Yield the states of one setting: pairs that differ in one snippet and in the label.

    `pair_<edit>_<form>_yes` is sufficient and `pair_<edit>_<form>_no` is insufficient. Both show the same
    number of pieces, and the pieces they share sit in the same places. The form says where the near miss
    stands (`FORMS`): `swap` replaces the answer by it, `both` shows it in both states and replaces the answer
    by another piece, `beside` shows it beside the answer only. The edits:

      rN_<near miss>  the support of requirement N <-> a near miss of it (other entity, attribute or
                      qualifier, or the qualifier left out)
      link_absent     a bridge's link <-> another fact about A (both ends shown, nothing links them)
      direct          the answer stated in the question's own words <-> the fact about B alone
      stated          「AはBを上回る」 <-> a statement that compares something else
      corrected       a settled conflict with every support <-> the same with one support replaced
      variant         a second value that leaves a comparison as it is <-> one that flips it (`swap` only)

    The other pieces of a pair are near misses and facts beside the point, the same in both states, so
    that the count says nothing. A long article has only the square it forms with its twin.
    """
    if same_year(setting):
        return

    if setting.get("form") == "document":
        yield from document_square(setting, clean_snippets(record))
        return

    ok = clean_snippets(record)
    pieces = Pieces(setting, roles(setting), ok)
    own = random.Random(f"{setting['seed']}|pairs")

    found = {r: pieces.by("support", r) for r in pieces.reqs}
    if any(not v for v in found.values()):
        return
    support = {r: v[0] for r, v in found.items()}
    base = [support[r] for r in pieces.reqs]

    edits = candidates(setting, pieces, support, own)
    if setting.get("square"):
        yield from square_states(setting, pieces.role, ok, base)

    for name, yes, no in drawn(setting, edits, own):
        yield from pair_states(name, yes, no, pieces.role, ok, own)

    if "twin_of" in setting:
        return

    conflict = pieces.by("conflict")
    if conflict and own.random() < ALONE["conflict"]:
        yield "conflict", base + conflict[:1]

    if own.random() < ALONE["zero"]:
        yield "zero", []
