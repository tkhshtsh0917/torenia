"""The shapes of states and the constants that decide their sizes and kinds."""

from __future__ import annotations

from typing import Any

Role = tuple[str, str | None, str | None, str | None]
"""Role, requirement, near-miss type and entity key of a snippet's first fact."""


Item = str | tuple[str, list[str]]
"""What a state shows: a snippet ID, or an article ID with the paragraphs it keeps."""


Row = dict[str, Any]
"""One state (`torenia-state-v1`): question, evidence, roles, label and provenance."""


SCHEMA = "torenia-state-v1"


WHOLE = ("comparison", "direct")
"""Roles that answer the whole question in one snippet: 「AはBを上回る」 for a comparison, and for a bridge
question a snippet that states the answer in the question's own words (「日本で最も高い山の標高は…」)."""


SIZES = ((1, 1.0), (2, 1.5), (3, 4.0), (4, 2.0), (5, 2.5), (6, 1.5), (7, 1.0))
"""How many pieces a pair of states aims at, with weights. One real search returns three pieces and two
rounds return three to seven, so most pairs have three or more."""


PAIRS = 2
"""Pairs of states per setting. Few on purpose: more settings teach more than more states of one setting."""


WEIGHTS = (
    ("qualifier_dropped", 3.0),
    ("link_absent", 3.0),
    ("direct", 2.0),
    ("stated", 2.0),
    ("attribute", 1.5),
    ("qualifier", 1.5),
    ("variant", 3.0),
)
"""How much more often than the rest an edit is drawn, by a part of its name (the first that matches).
On real search the false stops were a condition the material did not state, a link it did not state, and a
statement close to the asked one; a sibling entity with a similar name was rare."""


LONE = ("qualifier_dropped", "link_absent", "corrected", "stated", "variant")
"""Edits that no twin can turn into a question of its own. A setting with a twin gets one pair of these."""


FORMS = dict(swap=0.3, both=0.4, beside=0.3)
"""How a pair shows its near miss: in place of the answer (insufficient state only), in both states, or
beside the answer (sufficient state only). `swap` and `beside` weigh the same, so the near miss is seen as
often with either label."""


ALONE = dict(conflict=0.15, zero=0.04)
"""Chances of the two states that have no partner: an open conflict (ambiguous) and no evidence at all."""
