"""Have a generator model write the question and evidence snippets for each setting (synthesis step 2).

The model only writes surface text. Every value it must state is fixed by the setting,
and `check` verifies with string matching that each snippet states its assigned facts
and nothing numeric or nominal from the other facts. Output is forced into a JSON
schema with vLLM structured outputs, so no fence stripping is needed.

    uv run torenia synth evidence --input settings.jsonl --model google/gemma-4-26B-A4B-it \\
        --revision 4d7ae4984b7db7de8f8457170b3f1a419ee76d52 --max-num-seqs 64 --output runs/gen
"""

from __future__ import annotations

from .attempts import seed_of, twin_start, write_chunk
from .cli import main
from .engine import bind, code_digest, configuration, load
from .instruction import (
    CORRECTION,
    INSTRUCTION,
    PARTS,
    RELIABILITY,
    SIBLING_STEMS,
    sibling_stems,
)
from .prompt import keys_of, prompt, qualifier_forms, statement, written
from .question import WHICH_ONLY, check_article_titles, check_question
from .run import run, summarize, write_all
from .schema import schema
from .shapes import ALL, MODELS, PROMPT_VERSION, Entry, Issue, Output
from .snippets import check, check_snippet, failing, real_issues
from .text import core, digits, norm, stated

__all__ = [
    "ALL",
    "CORRECTION",
    "Entry",
    "INSTRUCTION",
    "Issue",
    "MODELS",
    "Output",
    "PARTS",
    "PROMPT_VERSION",
    "RELIABILITY",
    "SIBLING_STEMS",
    "WHICH_ONLY",
    "bind",
    "check",
    "check_article_titles",
    "check_question",
    "check_snippet",
    "code_digest",
    "configuration",
    "core",
    "digits",
    "failing",
    "keys_of",
    "load",
    "main",
    "norm",
    "prompt",
    "qualifier_forms",
    "real_issues",
    "run",
    "schema",
    "seed_of",
    "sibling_stems",
    "stated",
    "statement",
    "summarize",
    "twin_start",
    "write_all",
    "write_chunk",
    "written",
]
