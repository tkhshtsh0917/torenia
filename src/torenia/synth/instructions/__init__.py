"""Have a generator model write the instruction and criteria texts of the decision questions.

The texts a decision model reads at training time must not come from the development agent's code.
This asks the generator for several wordings of each question. The meaning is
fixed by this package; the wording is the model's. Train and evaluation splits use different writers, as for
the evidence, so evaluation always runs on wordings the model has not seen.

Three questions:
  sufficient/direct     can every requirement of the question be answered from the evidence?
  sufficient/reversed   must the search go on? (the same judgement asked the other way round)
  requirement/direct    is this one requirement backed by the evidence? (`{requirement}` marks its place)

`--spec rules` adds the decision rules to what every wording must say (no knowledge fill for a paraphrased
target, no near relation in place of the asked one, the question's conditions must hold for the fact used,
plans are not outcomes, the asked precision, and what follows from a ranking or a stated calculation). The
wordings are then longer. The default, `--spec base`, is the first prompt, unchanged.

Every variant is checked for form here. Whether it keeps the meaning is for a person to read: the run
writes `review.md` next to the output for that.

    uv run torenia synth instructions --model google/gemma-4-26B-A4B-it --revision ... --tag train \\
        --output runs/instr-train
    uv run torenia synth instructions --dry-run --model google/gemma-4-26B-A4B-it --tag train --output /tmp/x
"""

from __future__ import annotations

from .checks import check, collect, review
from .cli import ask, build_parser, load_model, main, write
from .spec import (
    INSTRUCTION,
    LENGTH,
    LIMITS,
    MODELS,
    PLACEHOLDER,
    PROMPT_VERSION,
    PROMPT_VERSIONS,
    RULES,
    SLOT,
    SPEC,
    Issue,
    Variant,
    prompt,
    prompt_sha256,
    schema,
    spec_text,
)

__all__ = [
    "INSTRUCTION",
    "Issue",
    "LENGTH",
    "LIMITS",
    "MODELS",
    "PLACEHOLDER",
    "PROMPT_VERSION",
    "PROMPT_VERSIONS",
    "RULES",
    "SLOT",
    "SPEC",
    "Variant",
    "ask",
    "build_parser",
    "check",
    "collect",
    "load_model",
    "main",
    "prompt",
    "prompt_sha256",
    "review",
    "schema",
    "spec_text",
    "write",
]
