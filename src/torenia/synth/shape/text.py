"""Which sentences must stay whole, and how the rest of a piece is cut and laid out."""

from __future__ import annotations

import random
import re
import unicodedata
from collections.abc import Callable

from torenia.synth.evidence.text import norm
from torenia.synth.settings import BOILERPLATE

from .rates import Piece


def assigned(piece: Piece) -> list[str]:
    """Every string of the piece's facts that the text was required to hold."""
    out: list[str] = []
    for f in piece["facts"]:
        surface = f.get("surface", {})
        out += [f["key"], f["value"], surface.get("value", ""), f.get("supersedes", ""), surface.get("supersedes", "")]
        out += [f["qualifier"].removesuffix("の"), surface.get("qualifier", "").removesuffix("の")]
        out += [f["attribute"], surface.get("attribute", ""), f.get("compares", {}).get("key", "")]

    return [x for x in dict.fromkeys(out) if x]


def normalized(text: str) -> tuple[str, list[int]] | None:
    """The text as norm() writes it, and for each of its characters the index of the character it came from.

    None when norm() of the whole text differs from the characters normalized one by one (combining marks).
    """
    chars: list[str] = []
    origin: list[int] = []
    for i, c in enumerate(text):
        for d in unicodedata.normalize("NFKC", c):
            chars.append(d)
            origin.append(i)

    out = "".join(chars)
    drop = {m.start() for m in re.finditer(r"(?<=\d),(?=\d{3})", out)}
    out = "".join(c for j, c in enumerate(out) if j not in drop)
    origin = [i for j, i in enumerate(origin) if j not in drop]

    return (out, origin) if out == norm(text) else None


def kept(text: str, strings: list[str]) -> tuple[int, int]:
    """The span of sentences that must stay whole: from the first to the last one that holds an assigned string.

    Strings are found as the generation check finds them, however they are written (１，５００円 holds 1500円).
    """
    mapped = normalized(text)
    if mapped is None:
        return 0, len(text)

    body, origin = mapped
    needles = [n for n in map(norm, strings) if n]
    found = [(origin[m.start()], origin[m.end() - 1] + 1) for n in needles for m in re.finditer(re.escape(n), body)]
    if not found:
        return 0, len(text)

    first, last = min(a for a, _ in found), max(b for _, b in found)
    start = text.rfind("。", 0, first) + 1
    end = text.find("。", last)

    return start, len(text) if end < 0 else end + 1


def trimmed(text: str, strings: list[str], chance: Callable[[str], bool], rng: random.Random, done: list[str]) -> str:
    """Cut into the sentences that hold no assigned string: the end, then the start."""
    start, end = kept(text, strings)
    if chance("cut_end") and len(text) - end >= 8:
        text = text[: rng.randint(end + 3, len(text) - 2)]
        done.append("cut_end")
    if chance("cut_start") and start >= 8:
        text = text[rng.randint(2, start - 3) :]
        done.append("cut_start")

    return text


def laid_out(
    piece: Piece, lines: list[str], look: str, chance: Callable[[str], bool], rng: random.Random, done: list[str]
) -> tuple[str, list[str]]:
    """The title and the lines as a page shows them: a heading, list marks, the title as a line, boilerplate."""
    title = piece["title"]
    named_in_text = all(f["key"] in piece["text"] for f in piece["facts"])  # false for a title-only snippet
    if look == "encyclopedia" and named_in_text:
        # An article is headed by what it is about.
        title = piece["facts"][0]["entity"]
        lines.insert(0, f"# {title}")
        done.append("heading")
    if chance("list_marks"):
        lines = [x if x.startswith("#") else f"- {x}" for x in lines]
        done.append("list_marks")
    if chance("title_first") and title:
        lines.insert(0, title)
        done.append("title_first")
    if chance("boilerplate"):
        for line in rng.sample(BOILERPLATE, rng.choice([1, 1, 2])):
            lines.insert(rng.choice([0, len(lines)]), line)
        done.append("boilerplate")
    if chance("no_title") and named_in_text:
        title = ""
        done.append("no_title")

    return title, lines
