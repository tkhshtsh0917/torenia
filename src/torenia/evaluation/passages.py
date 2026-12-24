"""Extract bounded, source-local passages from already downloaded HTML."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from html.parser import HTMLParser

_SKIP = {"style", "script", "svg", "nav", "footer", "template", "noscript", "rt", "rp", "iframe", "form"}
_VOID = set("area base br col embed hr img input link meta param source track wbr".split())
_HEAD = set("h1 h2 h3 h4 h5 h6".split())
_BOUNDARY = _HEAD | set("article aside div section main li ol ul p dl dt dd blockquote figcaption pre hr title".split())
_SCRIPTS = {k: str.maketrans("0123456789+-−", s) for k, s in (("sup", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁻"), ("sub", "₀₁₂₃₄₅₆₇₈₉₊₋₋"))}


@dataclass(frozen=True)
class Passage:
    heading: str
    text: str
    kind: str
    line: int


@dataclass
class _Table:
    caption: str = ""
    group: str = ""
    stacking: bool = False
    headers: list[str] = field(default_factory=list)
    cells: list[tuple[str, str]] = field(default_factory=list)
    spans: dict[int, tuple[int, str, str]] = field(default_factory=dict)
    cell: str = ""
    width: int = 1
    height: int = 1
    line: int = 0
    in_row: bool = False

    def carry(self) -> None:
        while len(self.cells) in self.spans:
            col = len(self.cells)
            left, tag, value = self.spans.pop(col)
            self.cells.append((tag, value))
            if left > 1:
                self.spans[col] = (left - 1, tag, value)

    def finish_cell(self, value: str) -> None:
        if self.cell == "caption":
            self.caption = value
        elif self.cell:
            self.carry()
            tag = "merged" if self.cell == "td" and self.width > 1 else self.cell
            for _ in range(self.width):
                if len(self.cells) >= 128:
                    raise ValueError("too many table columns")
                if self.height > 1:
                    self.spans[len(self.cells)] = (self.height - 1, tag, value)
                self.cells.append((tag, value))
        self.cell = ""

    def finish_row(self) -> str:
        self.in_row = False
        self.carry()
        cells, self.cells = self.cells, []
        if all(tag == "th" for tag, _ in cells):
            if cells:
                labels = [s for _, s in cells]
                if len(set(labels)) == 1:
                    self.group = labels[0]
                    self.headers = []
                else:
                    if self.stacking and len(self.headers) == len(labels):
                        labels = [
                            " / ".join(dict.fromkeys(filter(None, [a, b])))
                            for a, b in zip(self.headers, labels, strict=True)
                        ]
                    self.headers = labels
                self.stacking = True
            return ""
        self.stacking = False
        if any(tag == "merged" for tag, _ in cells):
            return ""
        headers = self.headers if len(self.headers) == len(cells) else [""] * len(cells)
        values = [f"{h}＝{s}" if h and s else s for h, (_, s) in zip(headers, cells, strict=True)]
        return " ｜ ".join(values).strip(" ｜") if any(values) else ""


def _span(v: str) -> int:
    return int(v) if re.fullmatch("[1-9][0-9]?", v) else 1


class _Reader(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.blocks: list[Passage] = []
        self.headings: dict[int, str] = {}
        self.scopes: list[tuple[str, dict[int, str]]] = []
        self.title = ""
        self.label = ""
        self.parts: list[str] = []
        self.line = 1
        self.skip = ""
        self.depth = 0
        self.tables: list[_Table] = []
        self.script = ""
        self.term = ""

    def take(self) -> str:
        value = " ".join("".join(self.parts).split())
        self.parts.clear()
        return value

    def emit(self, text: str, kind: str, line: int, caption: str = "") -> None:
        path = " / ".join(dict.fromkeys(filter(None, [self.title, *self.headings.values(), caption])))
        if len(path) > 160:
            path = path[:78] + " … " + path[-78:]
        if not text or (kind == "row" and len(text) > 480):
            return
        # Never cut through a number, unit, or cell to meet the display limit.
        for piece in [text] if len(text) <= 480 else re.split(r"(?<=[。！？])", text):
            if piece.strip() and len(piece) <= 480:
                self.blocks.append(Passage(path, piece.strip(), kind, line))

    def flush(self) -> None:
        value = self.take()
        if not value:
            return
        if self.label == "title":
            self.title = value
        elif self.label in _HEAD:
            level = int(self.label[1])
            self.headings = {i: s for i, s in self.headings.items() if i < level}
            self.headings[level] = value
            self.term = ""
        elif self.label == "dt":
            self.term = value
        else:
            self.emit(value, "text", self.line, self.term if self.label == "dd" else "")

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self.skip:
            self.depth += int(tag == self.skip)
            return
        a = {k: v or "" for k, v in attrs}
        if (
            tag in _SKIP
            or "hidden" in a
            or a.get("aria-hidden") == "true"
            or (tag == "sup" and ("reference" in a.get("class", "") or "mw:Extension/ref" in a.get("typeof", "")))
        ):
            if tag not in _VOID:
                self.skip, self.depth = tag, 1
            return
        if tag == "table":
            if not self.tables:
                self.flush()
                self.label = ""
            self.tables.append(_Table())
            return
        if len(self.tables) > 1:
            return
        if tag in _SCRIPTS:
            self.script = tag
        elif tag == "br":
            self.parts.append(" ｜ " if self.tables else " ")
        elif tag == "img" and a.get("alt", "").strip():
            self.parts.append("【" + a["alt"].strip() + "】")
        elif self.tables:
            t = self.tables[-1]
            if tag == "tr":
                if t.in_row:
                    self.handle_endtag("tr")
                t.in_row, t.line = True, self.getpos()[0]
            elif tag in {"caption", "th", "td"}:
                t.finish_cell(self.take())
                t.cell = tag
                t.width, t.height = _span(a.get("colspan", "")), _span(a.get("rowspan", ""))
            elif tag in _BOUNDARY:
                self.parts.append(" ")
        elif tag in _BOUNDARY:
            self.flush()
            if tag in {"article", "section", "aside", "main"}:
                self.scopes.append((tag, self.headings.copy()))
            self.label, self.line = tag, self.getpos()[0]

    def handle_endtag(self, tag: str) -> None:
        if self.skip:
            self.depth -= int(tag == self.skip)
            if not self.depth:
                self.skip = ""
            return
        if len(self.tables) > 1:
            if tag == "table":
                self.tables.pop()
                self.parts.append(" ")
            return
        if tag == self.script:
            self.script = ""
        if self.tables:
            t = self.tables[-1]
            if tag in {"td", "th", "caption", "tr", "table"}:
                t.finish_cell(self.take())
            if tag in {"tr", "table"} and t.in_row:
                self.emit(t.finish_row(), "row", t.line, " / ".join(filter(None, [t.caption, t.group])))
            if tag == "table":
                self.tables.pop()
            elif tag in _BOUNDARY:
                self.parts.append(" ")
        elif tag in _BOUNDARY:
            self.flush()
            self.label = ""
            if self.scopes and self.scopes[-1][0] == tag:
                _, self.headings = self.scopes.pop()
            if tag == "dl":
                self.term = ""

    def handle_data(self, data: str) -> None:
        if self.skip or len(self.tables) > 1 or (self.tables and not self.tables[-1].cell):
            return
        if self.script:
            data = data.translate(_SCRIPTS[self.script])
        self.parts.append(data)


def extract(html: str) -> list[Passage]:
    """Read static body text and ordinary tables. Omit nested tables and oversized atomic passages."""
    reader = _Reader()
    reader.feed(html)
    reader.close()
    if not reader.tables:
        reader.flush()
    return reader.blocks
