"""A piece, and every piece of a row, in the shape of a real search result."""

from __future__ import annotations

import random
import re

from torenia.synth.evidence.text import norm
from torenia.synth.settings import ENCYCLOPEDIA_HOST, host_of

from .rates import LOOKS, RATES, VERSION, Piece, Row
from .text import assigned, laid_out, trimmed


def shape(piece: Piece, rng: random.Random) -> Piece:
    """One piece in the shape of a real search result. The facts it states are the same."""
    look = rng.choices([name for name, _ in LOOKS], [w for _, w in LOOKS])[0]

    def chance(change: str) -> bool:
        return rng.random() < RATES[change][look]

    strings = assigned(piece)
    present = [norm(x) for x in strings if norm(x) in norm(piece["title"] + "\n" + piece["text"])]
    done: list[str] = []

    text = trimmed(piece["text"], strings, chance, rng, done)
    lines = [x for x in re.split(r"(?<=。)", text) if x] if chance("lines") else [text]
    done += ["lines"] if len(lines) > 1 else []
    title, lines = laid_out(piece, lines, look, chance, rng, done)

    text = "\n".join(lines)
    if any(x not in norm(title + "\n" + text) for x in present):
        title, text, done = piece["title"], piece["text"], ["unchanged"]

    site = piece["site"]
    host = (ENCYCLOPEDIA_HOST if look == "encyclopedia" else host_of(site)) if chance("host") else site

    return dict(piece, site=host, site_name=site, title=title, text=text, shape=dict(look=look, changes=done))


def reshape(row: Row, seed: str) -> Row:
    """A row with every piece shaped. A piece looks the same in every state of its setting."""
    evidence = []
    for piece in row["evidence"]:
        if "parts" in piece:
            evidence.append(dict(piece, site=host_of(piece["site"]), site_name=piece["site"]))
        else:
            evidence.append(shape(piece, random.Random(f"{seed}|{row['group']}|{piece['id']}")))

    provenance = dict(row["provenance"], shape=dict(version=VERSION, seed=seed))
    return dict(row, evidence=evidence, provenance=provenance)
