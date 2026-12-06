"""Build labeled evidence states from generated settings (synthesis step 3).

Each setting yields a group of states that differ only in which snippets are shown.
The label follows from the snippet roles fixed by the setting, never from a model:

  sufficient    every requirement has its support (or correction) snippet and every conflicting value
                shown is settled by a correction snippet for that requirement
  ambiguous     every requirement is supported but a conflict snippet gives another value, unsettled
  insufficient  at least one requirement has no support or correction snippet

Contrasts are count-matched where possible (a missing support is replaced, not dropped), and
supported states also appear with near-miss decoys, so neither the number of snippets nor the
presence of a decoy reveals the label. The command's report says how far such shortcuts still get.

Bridge settings (`torenia-setting-v3`) use the same states: `r1` is the link from A to B and `r2` the attribute
of B, so a missing `r1` shows B's attribute without anything saying that B is the entity asked about.
Document settings show one long article, and the states differ in which paragraphs it keeps.

`--policy pairs` builds the states in pairs instead: two states of the same size, with the same pieces in
the same places except one, and opposite labels. With one state per contrast kind the number of pieces alone
gives the label away; with pairs, every size has as many sufficient states as insufficient ones.

The states of a setting are a pure function of its seed. Do not reorder the calls on `rng`.

    uv run torenia synth states --settings settings.jsonl --generations runs/gen --output states.jsonl
"""

from __future__ import annotations

from .audit import audit, lexical_guess
from .build import build
from .cli import main
from .kinds import document_states, states
from .labels import clean_snippets, expected_label, label_of, roles, same_year, supported
from .pairs import paired
from .shapes import ALONE, FORMS, LONE, PAIRS, SCHEMA, SIZES, WEIGHTS, WHOLE, Item, Role, Row

__all__ = [
    "ALONE",
    "FORMS",
    "Item",
    "LONE",
    "PAIRS",
    "Role",
    "Row",
    "SCHEMA",
    "SIZES",
    "WEIGHTS",
    "WHOLE",
    "audit",
    "build",
    "clean_snippets",
    "document_states",
    "expected_label",
    "label_of",
    "lexical_guess",
    "main",
    "paired",
    "roles",
    "same_year",
    "states",
    "supported",
]
