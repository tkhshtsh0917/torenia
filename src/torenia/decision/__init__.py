"""The decision model without any other library around it: its prompt, and its probabilities from Transformers.

An export directory holds the model (`config.json`, `model.safetensors`), the tokenizer (`tokenizer.json`)
and the contract `decision-inference.json`. The contract fixes what training fixed: the text before and
after the question (`prompt_prefix`, `prompt_suffix`), the candidate codes and their token IDs, and the
longest input in tokens. A decision is one forward pass: the prompt ends where the answer code would be
written, and the probabilities are the softmax over the output-head rows of the candidate codes.

The prompt format and the way the probabilities are read are those of saihai's training code, from which
torenia's training loop is adapted (https://github.com/hotchpotch/saihai, Apache-2.0). `canonical_json`, `render` and `DecisionModel.predict`
are adapted from `saihai/protocol.py` and `saihai/model.py` at commit
4c84b1ab2f4017341183f09c579cf30955498b01. torenia does not import saihai.

The model is loaded as a causal language model, so the image encoder of the Qwen3.5 base is never
loaded. The decision is text-only: it was trained and checked on text evidence alone.
"""

from __future__ import annotations

from .model import DecisionModel
from .prompt import CONTRACT, KINDS, PROMPT_VERSION, Json, canonical_json, read_contract, render

__all__ = ["CONTRACT", "DecisionModel", "Json", "KINDS", "PROMPT_VERSION", "canonical_json", "read_contract", "render"]
