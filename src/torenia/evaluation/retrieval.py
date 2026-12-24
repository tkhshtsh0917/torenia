"""A frozen pool for comparing two explicit search requirements. No implicit I/O."""

from __future__ import annotations

import math
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import zip_longest
from urllib.parse import urlsplit

from torenia.evaluation.predict import Record
from torenia.relevance import records

from .passages import Passage
from .research.loop import SUBQUERY


@dataclass(frozen=True)
class Page:
    url: str
    digest: str
    blocks: Sequence[Passage]


@dataclass(frozen=True)
class Hit:
    url: str
    digest: str
    block: Passage
    query: str
    rank: int
    block_index: int

    def evidence(self) -> dict[str, str]:
        return dict(source=urlsplit(self.url).hostname or "", title=self.block.heading, text=self.block.text)


def _terms(text: str) -> set[str]:
    chars = "".join(x for x in unicodedata.normalize("NFKC", text).casefold() if x.isalnum())
    return {chars[i : i + 2] for i in range(max(1, len(chars) - 1)) if chars}


def _best(page: Page, query: str) -> Passage | None:
    query = query.removesuffix("を教えてください。")
    terms = _terms(query)
    # Repeating a document title in prose should not outweigh the requested attribute.
    shared = _terms(page.blocks[0].heading.split(" / ")[0]) if page.blocks else set()

    def match(block: Passage) -> float:
        body = _terms(block.text)
        overlap = terms & body
        if not overlap and query not in block.heading:
            return 0
        if block.text.rstrip("。?？") in {query + "を教えてください", query + "は"}:
            return 0
        covered = overlap | (terms & _terms(block.heading))
        focus = covered - shared
        label = block.text.split(" ｜ ", 1)[0].split("＝", 1)[0].strip()
        exact = block.kind == "row" and len(label) >= 2 and label in query and label not in block.heading
        return (len(focus) + (min(8, 2 * len(label)) if exact else 0) + 0.1 * len(covered & shared)) / (
            1 + len(body) / 600
        )

    if not page.blocks:
        return None
    best = max(page.blocks, key=match)
    return best if match(best) > 0 else None


def retrieve(queries: Sequence[str], search: Callable[[str], Sequence[Page]]) -> list[Hit]:
    """One search per distinct query, up to three pages each, one block per page per query."""
    if not 1 <= len(queries) <= 2 or any(not q.strip() for q in queries) or len(set(queries)) != len(queries):
        raise ValueError("provide one or two distinct, explicit queries")
    streams = []
    for query in queries:
        stream = []
        for rank, page in enumerate(search(query)[:3], 1):
            block = _best(page, query)
            if block:
                stream.append(Hit(page.url, page.digest, block, query, rank, page.blocks.index(block)))
        streams.append(stream)
    seen = set()
    pool = []
    for group in zip_longest(*streams):
        for hit in group:
            if hit is None:
                continue
            doc = hit.evidence()
            identity = (doc["source"], doc["title"], doc["text"])
            if identity not in seen:
                seen.add(identity)
                pool.append(hit)
    return pool[:5]


@dataclass(frozen=True)
class Selection:
    positions: list[int]
    scores: list[list[float]]


def select(
    pool: Sequence[Hit], queries: Sequence[str], predict: Callable[[Record], float], *, subquery: bool = False
) -> Selection:
    """Select at most two zero-based positions. Keep each winner and fill a collision by the sum."""
    if not 1 <= len(queries) <= 2 or any(not q.strip() for q in queries):
        raise ValueError("provide one or two questions")
    if not pool:
        return Selection([], [])
    passages = [dict(id=str(i), **hit.evidence()) for i, hit in enumerate(pool)]
    scores = []
    for query in queries:
        row = []
        for rec in records(query, passages):
            if subquery:
                rec["input"]["instructions"] = SUBQUERY
            value = predict(rec)
            if isinstance(value, bool) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("invalid score")
            row.append(value)
        scores.append(row)
    indices = range(len(pool))
    winners = [max(indices, key=row.__getitem__) for row in scores]
    rest = sorted(indices, key=lambda i: -sum(row[i] for row in scores))
    return Selection(list(dict.fromkeys(winners + rest))[:2], scores)
