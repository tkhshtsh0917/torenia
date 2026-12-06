"""Give settings a twin: the same snippets under another question.

A state without the answer shows one support fewer than its partner, so a reader of the evidence alone
could tell the two apart without the question, even with every other measure taken. A twin removes
that. It asks what the first setting uses as a near miss, so the two questions and two sets of evidence
form a square:

                      evidence with S    evidence with N
    question of A     sufficient         insufficient
    question of A~t   insufficient       sufficient

Each set of evidence is seen once with either label, and so is each question. The snippets of a twin are
those of its setting, word for word: the generator writes one more question and nothing else.

Two kinds of twin:

  swap   the twin asks the near miss N in place of the answer S: a neighbouring attribute, another
         condition, and for a question with one requirement also a sibling entity or a related entity.
  named  for a bridge: the twin names B and asks its attribute directly (「富士山の標高は？」). A snippet that
         answers in the question's words (「日本で最も高い山の標高は…」) answers the bridge and not the twin; the
         fact about B alone answers the twin and not the bridge.

    uv run torenia synth twins --input settings.jsonl --output settings.twinned.jsonl

In a long article the twin asks what another paragraph states, and the square shows the article without one
paragraph or the other. Compare settings, and settings where nothing can be exchanged, are passed on without
a twin.
"""

from __future__ import annotations

from .cli import main
from .edits import beside_the_point, named, swapped
from .make import NAMED_WEIGHT, twinned
from .options import SWAPS, can_swap, heads, options

__all__ = [
    "NAMED_WEIGHT",
    "SWAPS",
    "beside_the_point",
    "can_swap",
    "heads",
    "main",
    "named",
    "options",
    "swapped",
    "twinned",
]
