"""Keep the states whose constructed label every verifier confirms (synthesis step 4).

torenia trains a stop-or-search decision, so agreement is judged on that binary: a verifier
confirms a state when it says sufficient exactly when the construction says sufficient.
States a verifier contradicts, or answers in an invalid form, go to a boundary file
instead of being dropped, so they can be inspected and spot-checked first.

    uv run torenia synth accept --states states.jsonl --settings settings.jsonl --split train \\
        --verifier runs/ver-a --verifier runs/ver-b --rule constructed --output train.jsonl

With `--rule constructed` the constructed label is kept, and the verifiers only point at defects. A stricter
rule that sets aside every state a verifier doubts removes mostly states that lack a condition or hold an
open conflict, which are the states the model most needs; the construction is usually right there. The
defects a verifier finds, such as a question that asks another attribute than its setting, are caught
before the verifiers (torenia.synth.evidence, torenia.synth.states). So a state built as sufficient is set aside only when every verifier says the search
must go on. A pair of states is kept or set aside together, so that every size keeps as many sufficient
states as insufficient ones; so are the four states of a square (torenia.synth.twins). The verdicts are
recorded in every row.
"""

from __future__ import annotations

from .cli import build_parser, load, main
from .rows import judged, kind_family, report, with_facts
from .verdicts import (
    BY_CONSTRUCTION,
    SCHEMA,
    Row,
    State,
    Verifier,
    decide,
    load_verifier,
    mates,
    verifier_records,
)

__all__ = [
    "BY_CONSTRUCTION",
    "Row",
    "SCHEMA",
    "State",
    "Verifier",
    "build_parser",
    "decide",
    "judged",
    "kind_family",
    "load",
    "load_verifier",
    "main",
    "mates",
    "report",
    "verifier_records",
    "with_facts",
]
