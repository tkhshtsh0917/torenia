"""A written snippet or paragraph as the checks read it."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from torenia.synth.settings import Fact, Setting

from .shapes import Issue, Output
from .text import norm


@dataclass
class Shown:
    """The normalised text and title of a piece, the text the facts must be found in (`body`), and the facts
    the piece carries."""

    sid: str
    piece: dict[str, Any]
    doc: dict[str, Any] | None
    text: str
    title: str
    body: str
    own: list[Fact]
    title_only: bool

    @property
    def named_text(self) -> str:
        return self.title + "\n" + self.text


def shown(setting: Setting, out: Output, s: dict[str, Any], issues: list[Issue]) -> Shown:
    """Read a piece. A paragraph is checked on its own text: it must still hold its facts when others are
    removed. The writers often name the entity in a title-only text anyway, and repairs rarely fix it.
    Such a snippet reads as an ordinary named one, which changes no label,
    so it is checked as one instead of failing the whole setting."""
    facts = {f["id"]: f for f in setting["facts"]}
    docs = {d["id"]: d for d in setting.get("documents", [])}
    doc = docs.get(s.get("document"))
    text = norm(out[s["id"]]["text"])
    title = norm(out[doc["id"]]["title"] if doc else out[s["id"]]["title"])
    own = [facts[fid] for fid in s["facts"]]

    title_only = s.get("mention") == "title_only"
    if title_only and any(norm(f["key"]) in text for f in own):
        issues.append((s["id"], "note: title-only written as named", ""))
        title_only = False

    return Shown(s["id"], s, doc, text, title, text if doc else title + "\n" + text, own, title_only)
