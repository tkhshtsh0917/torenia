"""The shapes of a generation and its issues, and the models a prompt was written for."""

from __future__ import annotations

from typing import Any

Output = dict[str, Any]
"""What the model wrote for one setting: `question`, and per snippet or article `title` and `text`."""


Issue = tuple[str, str, Any]
"""Where (an output key), what kind of problem, and a detail. A kind that starts with `note` does not fail."""


Entry = dict[str, Any]
"""One line of generations.jsonl: the attempts, the merged output and its issues."""


# The version of the prompt and the check, recorded in every row's provenance.
PROMPT_VERSION = "torenia-generate-v11"


ALL = None


MODELS = ("google/gemma-4-26B-A4B-it", "Qwen/Qwen3.8-27B")
