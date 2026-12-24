"""Opt-in recovery for empty static pages and unfilled review pools. No I/O."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from .focused import _CHROME, _ROLES, _ContentReader, extract_content
from .passages import _SKIP, _VOID, Passage
from .retrieval import Hit

Method = Literal["standard", "form_main", "layout_prose", "empty"]


@dataclass(frozen=True)
class Extraction:
    """Record the path used alongside the original page digest and line numbers."""

    blocks: tuple[Passage, ...]
    method: Method
    observations: tuple[str, ...] = ()


_CONTROLS = {"button", "textarea", "select", "option", "output", "label", "datalist"}
_HIDDEN = re.compile(r"(?:^|;)\s*(?:display\s*:\s*none|visibility\s*:\s*hidden)\b", re.I)


class _RecoveryReader(_ContentReader):
    """Read a single main inside a form, or self-contained paragraphs in nested data cells."""

    def __init__(self, method: Literal["form_main", "layout_prose"]) -> None:
        super().__init__()
        self.method = method
        self.invalid = False
        self.active = False
        self.wrapper = False
        self.saw_form = False
        self.saw_main = False
        self.layout: list[str] = []
        self.observations: set[str] = set()
        self.edit_scopes: list[tuple[str, bool]] = []
        self.discard_text = False
        self.table_start = 0
        self.discard_table = False

    def flush(self) -> None:
        if self.discard_text:
            if any(part.strip() for part in self.parts):
                self.observations.add("rejected_structure")
            # Deleting a unit or a qualifier can change the meaning of the whole passage.
            self.parts.clear()
            self.discard_text = False
        else:
            super().flush()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        # Labels hide their text but can wrap the input itself.
        a = {k: (v or "").strip() for k, v in attrs}
        editable = tag in {"textarea", "select"} or (tag == "input" and a.get("type", "").lower() != "hidden")
        if self.active and self.skip in {"", "label"} and editable:
            self.invalid = True
            self.observations.add("editable")
        if self.skip:
            super().handle_starttag(tag, attrs)
            return
        if tag in {"form", "script"}:
            self.observations.add(tag)
        if tag == "table" and self.layout:
            self.observations.add("nested_table")
        classes = f"{a.get('class', '')} {a.get('id', '')}".lower()
        wrapper = self.method == "form_main" and tag == "form"
        if (
            tag in _CONTROLS
            or (tag == "dialog" and "open" not in a)
            or (tag in _SKIP and not wrapper)
            or "hidden" in a
            or "inert" in a
            or a.get("aria-hidden", "").lower() == "true"
            or a.get("role", "").lower() in _ROLES
            or _HIDDEN.search(a.get("style", ""))
            or (tag not in {"html", "body"} and _CHROME.search(classes))
        ):
            if self.tables:
                # Dropped cells or rows can silently move a value to a different header.
                self.discard_table = True
            elif self.active and (tag in _CONTROLS or a.get("aria-hidden", "").lower() == "true" or "inert" in a):
                # Accessibility and interaction flags can hide text from the parser
                # while leaving it visible on the page.
                self.discard_text = True
            if tag not in _VOID:
                self.skip, self.depth = tag, 1
            return

        # Inherit editing state even through wrappers outside the recovered region.
        editing = bool(self.edit_scopes and self.edit_scopes[-1][1])
        if "contenteditable" in a:
            state = a["contenteditable"].lower()
            if state in {"", "true", "plaintext-only", "false"}:
                editing = state != "false"
        if tag not in _VOID and (editing or self.edit_scopes):
            self.edit_scopes.append((tag, editing))

        if self.method == "form_main":
            if wrapper:
                if self.saw_form or self.active:
                    self.invalid = True
                self.wrapper = self.saw_form = True
                return
            if tag == "main":
                if not self.wrapper:
                    return
                if self.saw_main:
                    self.invalid = True
                self.saw_main = self.active = True
        elif tag in {"table", "td", "th"}:
            if self.active or (tag != "table" and (not self.layout or self.layout[-1] != "table")):
                self.invalid = True
            self.layout.append(tag)
            return
        elif tag == "p" and self.layout[-4:] == ["table", "td", "table", "td"]:
            if self.active:
                self.invalid = True
            self.active = True
        if self.active and editing:
            self.invalid = True
            self.observations.add("editable")
        if self.active or tag == "title":
            super().handle_starttag(tag, attrs)
            if tag == "table" and len(self.tables) == 1:
                # The parent reader flushes any preceding text when the table opens.
                self.table_start = len(self.blocks)

    def handle_endtag(self, tag: str) -> None:
        if self.skip:
            super().handle_endtag(tag)
            return
        if self.edit_scopes and self.edit_scopes[-1][0] == tag:
            self.edit_scopes.pop()
        if self.method == "form_main":
            if tag == "form":
                if not self.wrapper or self.active:
                    self.invalid = True
                self.wrapper = False
                return
            if tag == "main" and self.wrapper:
                if not self.active or self.tables:
                    self.invalid = True
                super().handle_endtag(tag)
                self.active = False
                return
        elif tag in {"table", "td", "th"}:
            if self.active or not self.layout or self.layout.pop() != tag:
                self.invalid = True
            return
        elif tag == "p" and self.active:
            super().handle_endtag(tag)
            self.active = False
            return
        if self.active or tag == "title":
            super().handle_endtag(tag)
            if tag == "table" and not self.tables and self.discard_table:
                del self.blocks[self.table_start :]
                self.discard_table = False
                self.observations.add("rejected_structure")

    def handle_data(self, data: str) -> None:
        if self.active or self.label == "title":
            super().handle_data(data)

    def finish(self) -> tuple[Passage, ...]:
        self.close()
        if self.invalid or self.skip or self.tables or self.wrapper or self.active or self.layout or self.edit_scopes:
            self.observations.add("rejected_structure")
            return ()
        if self.method == "layout_prose":
            # Keep prose, never infer column bindings or join detached numbers across cells.
            return tuple(b for b in self.blocks if b.kind == "text" and len(b.text) >= 40)
        return tuple(self.blocks)


def extract(html: str) -> Extraction:
    """Keep every nonempty focused extraction intact. Retry only empty static HTML."""
    try:
        return _extract(html)
    except ValueError as exc:
        # The standard API raises on oversized tables. Isolate just this limit per page.
        if exc.args != ("too many table columns",):
            raise
        return Extraction((), "empty", ("rejected_structure",))


def _extract(html: str) -> Extraction:
    if blocks := extract_content(html):
        return Extraction(tuple(blocks), "standard")
    methods: tuple[Literal["form_main", "layout_prose"], ...] = ("form_main", "layout_prose")
    observed: set[str] = set()
    for method in methods:
        reader = _RecoveryReader(method)
        reader.feed(html)
        if recovered := reader.finish():
            return Extraction(recovered, method)
        observed.update(reader.observations)
    return Extraction((), "empty", tuple(sorted(observed)))


def supplement(existing: Sequence[Hit], expanded: Sequence[Hit]) -> list[Hit]:
    """Fill a five-hit pool in order. Keep existing provenance on exact evidence repeats."""
    if len(existing) > 5:
        raise ValueError("expected at most five existing hits")
    result = list(existing)
    seen = {(h.evidence()["source"], h.block.heading, h.block.text) for h in result}
    for hit in expanded:
        if len(result) == 5:
            break
        identity = hit.evidence()["source"], hit.block.heading, hit.block.text
        if identity not in seen:
            result.append(hit)
            seen.add(identity)
    return result
