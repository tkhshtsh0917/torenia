"""Give the evidence of accepted rows the shapes that real search results have.

The generator writes tidy paragraphs: whole sentences, a headline, a site name. Real search results do
not look like that: many pieces end in the middle of a sentence, most have line breaks, some have no
title, the source is a host name, and encyclopedia pages come with `# heading` lines and `- ` list items. A model
trained on tidy text has to cope with all of that at once on its first real search.

This step rewrites the form of each piece and nothing else:

- The sentences that hold a piece's assigned facts are kept whole. Only other sentences are cut short.
- What is added (line breaks, heading and list marks, lines such as 「関連記事」) states nothing.
- The shape of a piece is drawn from the seed, the setting and the snippet, never from its role or the
  label, so the two states of a pair show a shared piece in the same shape.
- After shaping, every assigned string must still be there; otherwise the piece keeps its text.

    uv run torenia synth shape --input train.jsonl --seed shape --output train.shaped.jsonl

Rows of long articles (document settings) only get the host name.
"""

from __future__ import annotations

from .cli import main
from .pieces import reshape, shape
from .rates import LOOKS, RATES, VERSION, Piece, Row
from .text import assigned, kept, laid_out, trimmed

__all__ = [
    "LOOKS",
    "Piece",
    "RATES",
    "Row",
    "VERSION",
    "assigned",
    "kept",
    "laid_out",
    "main",
    "reshape",
    "shape",
    "trimmed",
]
