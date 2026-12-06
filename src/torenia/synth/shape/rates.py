"""The looks a piece can take and how often each change is made."""

from __future__ import annotations

from typing import Any

VERSION = "torenia-shape-v1"
Row = dict[str, Any]
Piece = dict[str, Any]

LOOKS = (("page", 0.34), ("snippet", 0.33), ("encyclopedia", 0.33))
"""A passage of a web page, the short extract a search engine shows, a passage of an encyclopedia article."""

RATES: dict[str, dict[str, float]] = dict(
    cut_end=dict(page=0.2, snippet=0.65, encyclopedia=0.25),
    cut_start=dict(page=0.15, snippet=0.15, encyclopedia=0.05),
    lines=dict(page=0.85, snippet=0.85, encyclopedia=0.8),
    boilerplate=dict(page=0.4, snippet=0.3, encyclopedia=0.15),
    no_title=dict(page=0.15, snippet=0.15, encyclopedia=0.0),
    title_first=dict(page=0.25, snippet=0.15, encyclopedia=0.0),
    list_marks=dict(page=0.04, snippet=0.04, encyclopedia=0.33),
    host=dict(page=0.9, snippet=0.9, encyclopedia=1.0),
)
"""How often each change is made, by look. Set from that sample of real search results, not from labelled data."""
