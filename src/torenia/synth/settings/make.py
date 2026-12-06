"""One setting from its index and seed."""

from __future__ import annotations

import random
from collections.abc import Sequence

from .bridge import build_bridge
from .classic import build
from .document import as_document
from .entities import question_style
from .shapes import Setting


def make(
    index: int,
    base_seed: str,
    domains: Sequence[str],
    bridge: float = 0.0,
    document: float = 0.0,
    comparison: float = 0.0,
    near: bool = False,
    direct: bool = False,
    people: bool = False,
    styles: bool = False,
    mirror: bool = False,
    variants: float = 0.0,
) -> Setting:
    """One setting. The form is drawn from its own stream, so classic settings do not depend on the shares.

    `comparison`, `near`, `direct`, `people`, `styles` and `mirror` are off by default, and each draws from a
    stream of its own, so the settings without them stay as they were. Document settings do not use them.
    """
    pick = random.Random(f"{base_seed}:{index}|form").random()

    if pick < bridge:
        setting = build_bridge(index, base_seed, domains, near, direct, people, mirror)
    else:
        setting = build(index, base_seed, domains, comparison, near, people, mirror, variants)
        if pick < bridge + document and setting["kind"] != "compare":
            setting = as_document(build(index, base_seed, domains, comparison))

    if styles:
        setting["question_style"] = question_style(setting["seed"], setting["kind"])

    return setting
