"""Parity check: a GGUF served by llama.cpp's /v1/systemone against the Transformers export.

For every row this checks, in order:
1. text: the prompt of the training record (torenia.decision), the same code's prompt for the
   /v1/systemone request, and the prompt llama.cpp's own template engine renders
   (native/render_systemone) are byte-identical;
2. tokens: llama-server's tokenization of that prompt equals the training tokenizer's token IDs,
   and the server reports the same number of input tokens for the request;
3. probabilities: the server's noul probability against the Transformers export's.

Needs torch, transformers and tokenizers, with llama-server already serving the GGUF:

    uv run torenia check gguf --export RUN/export \\
        --server http://127.0.0.1:8099 --rows dev.jsonl --renderer render_systemone \\
        --template systemone.jinja --limit 200 --output parity.json
"""

from __future__ import annotations

from .cli import main
from .rows import Result, compare, summarize
from .server import logit, post, render_native

__all__ = ["Result", "compare", "logit", "main", "post", "render_native", "summarize"]
