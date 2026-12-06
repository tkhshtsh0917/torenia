"""The probabilities of the options from a Transformers export: one forward pass."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .prompt import Json, read_contract, render


class DecisionModel:
    """An export loaded with Transformers. Needs torch, transformers and tokenizers."""

    def __init__(self, directory: Path, device: str = "cuda", dtype: Any = None) -> None:
        """Load the language model, the tokenizer and the contract.

        Raises:
            ValueError: if a candidate token ID is outside the model's vocabulary.
        """
        import torch
        from tokenizers import Tokenizer
        from transformers import AutoModelForCausalLM

        self.contract = read_contract(directory)

        if dtype is None:
            dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32

        # A causal language model: for a Qwen3.5 export that still holds the image encoder, this loads
        # the language model alone.
        self.model = AutoModelForCausalLM.from_pretrained(
            directory, dtype=dtype, device_map={"": device}, attn_implementation="sdpa"
        ).eval()
        self.tokenizer = Tokenizer.from_file(str(directory / self.contract["tokenizer_file"]))

        ids: list[int] = self.contract["code_token_ids"]
        if any(not isinstance(i, int) or not 0 <= i < self.model.lm_head.out_features for i in ids):
            raise ValueError("a candidate token ID is outside the model's vocabulary")
        self.token_ids = ids

    def render(self, inp: Json) -> str:
        return render(inp, self.contract)

    def predict(self, inp: Json) -> Json:
        """The probabilities of the options of one input, at temperature 1.

        Raises:
            ValueError: if the prompt is longer than the contract allows. It is never cut.
        """
        import torch

        ids = self.tokenizer.encode(self.render(inp), add_special_tokens=False).ids
        if not ids or len(ids) > self.contract["max_input_tokens"]:
            raise ValueError("the input is longer than the contract allows; it is not cut")

        inputs = torch.tensor([ids], device=self.model.device)
        with torch.inference_mode():
            hidden = self.model.model(
                input_ids=inputs, attention_mask=torch.ones_like(inputs), use_cache=False
            ).last_hidden_state[:, -1:, :]
            logits = self.model.lm_head(hidden)[0, 0, self.token_ids].float()
            probabilities: list[float] = logits[: len(inp["options"])].softmax(-1).cpu().tolist()

        return dict(probabilities=probabilities, input_tokens=len(ids))
