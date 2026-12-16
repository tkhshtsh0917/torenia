"""The decision model's prompt, its GGUF metadata, and its loading of an export.

The tests of the model itself need torch, transformers (with Qwen3.5), tokenizers, safetensors and
accelerate, and are skipped where one is absent. They use a small random model, not the trained one.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from torenia import decision
from torenia.export import gguf

CODES = [chr(ord("A") + i) for i in range(26)]


def contract(**changes: Any) -> dict[str, Any]:
    base: dict[str, Any] = dict(
        codes=CODES,
        code_token_ids=list(range(10, 36)),
        prompt_prefix="<s>user\n",
        prompt_suffix="</s>\n<s>assistant\n",
        prompt_version=decision.PROMPT_VERSION,
        temperature=1.0,
        max_input_tokens=128,
        tokenizer_file="tokenizer.json",
        vocab_size=64,
    )
    return {**base, **changes}


def noul(question: str = "駅はいつ開業した？") -> dict[str, Any]:
    return dict(
        state=dict(question=question, evidence=[dict(number=1, text="1914年に開業した。")]),
        instructions="根拠は足りているか。",
        type="noul",
        options=[dict(label="false", description="足りない"), dict(label="true", description="足りる")],
    )


def test_canonical_json_matches_the_template_engine() -> None:
    value = {"a": [1, 2.5, 0.1 + 0.2, True, None], "b": {"c": '日本語 "quoted"'}}
    assert decision.canonical_json(value) == '{"a": [1, 2.5, 0.3, true, null], "b": {"c": "日本語 \\"quoted\\""}}'
    assert decision.canonical_json(1234567.891) == "1.23457e+06"

    with pytest.raises(ValueError):
        decision.canonical_json(float("nan"))
    with pytest.raises(ValueError):
        decision.canonical_json({1: "a"})


def test_render_is_the_training_prompt() -> None:
    prompt = decision.render(noul(), contract())

    assert prompt == (
        "<s>user\n"
        '{"instruction": "根拠は足りているか。", '
        '"state": {"question": "駅はいつ開業した？", "evidence": [{"number": 1, "text": "1914年に開業した。"}]}, '
        '"type": "noul", '
        '"options": [{"code": "A", "label": "false", "definition": "足りない"}, '
        '{"code": "B", "label": "true", "definition": "足りる"}]}'
        "</s>\n<s>assistant\n"
    )


def test_render_refuses_inputs_the_model_was_not_trained_on() -> None:
    swapped = noul()
    swapped["options"].reverse()
    with pytest.raises(ValueError):
        decision.render(swapped, contract())

    with pytest.raises(ValueError):
        decision.render(dict(noul(), type="rank"), contract())

    with pytest.raises(ValueError):
        decision.render(noul(), contract(codes=["A"], code_token_ids=[10]))


def test_read_contract_reads_the_earlier_file_name_when_the_new_one_is_absent(tmp_path: Path) -> None:
    (tmp_path / "decision-inference.json").write_text(json.dumps(contract(max_input_tokens=7)), encoding="utf-8")
    assert decision.read_contract(tmp_path)["max_input_tokens"] == 7

    (tmp_path / decision.CONTRACT).write_text(json.dumps(contract(max_input_tokens=9)), encoding="utf-8")
    assert decision.CONTRACT == "decision_inference.json"
    assert decision.read_contract(tmp_path)["max_input_tokens"] == 9


def test_decision_metadata_for_the_endpoint() -> None:
    metadata = gguf.decision_metadata(contract(), "qwen35")
    template = metadata.pop("tokenizer.chat_template.systemone")

    assert metadata == {
        "qwen35.decision.type": "pplx-decider",
        "qwen35.decision.max_input_tokens": 128,
        "qwen35.decision.compatibility.max_candidates": 26,
        "qwen35.decision.temperature.choice": 1.0,
        "qwen35.decision.temperature.noul": 1.0,
        "qwen35.decision.temperature.score": 1.0,
    }

    # The contract's prefix and suffix are in the template as string literals, and no placeholder is left.
    assert json.dumps("<s>user\n") in template and json.dumps("</s>\n<s>assistant\n") in template
    assert "at most 26 candidates" in template and "__" not in template

    for bad in (
        contract(code_token_ids=list(range(10, 35))),
        contract(code_token_ids=[10] * 26),
        contract(codes=["a", *CODES[1:]]),
        contract(code_token_ids=[*range(10, 35), 64]),
        contract(temperature=0.0),
        contract(prompt_version="another"),
    ):
        with pytest.raises(ValueError):
            gguf.decision_metadata(bad, "qwen35")


def tiny_export(directory: Path) -> None:
    """A small random Qwen3.5 model with an image encoder, a word-level tokenizer, and a contract."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    pytest.importorskip("safetensors")
    pytest.importorskip("accelerate")
    if not hasattr(transformers, "Qwen3_5ForConditionalGeneration"):
        pytest.skip("this transformers has no Qwen3.5")

    words = ["[UNK]", *CODES, *(f"w{i}" for i in range(37))]
    vocabulary = {word: i for i, word in enumerate(words)}
    tokenizer = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocabulary, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()

    text = dict(
        vocab_size=len(words), hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=2,
        linear_num_value_heads=4,
    )  # fmt: skip
    vision = dict(depth=1, hidden_size=16, intermediate_size=32, num_heads=2, out_hidden_size=32)

    torch.manual_seed(0)
    config = transformers.Qwen3_5Config(text_config=text, vision_config=vision)
    model = transformers.Qwen3_5ForConditionalGeneration(config)

    directory.mkdir()
    model.save_pretrained(directory)
    tokenizer.save(str(directory / "tokenizer.json"))
    made = contract(code_token_ids=[vocabulary[c] for c in CODES], vocab_size=len(words))
    (directory / decision.CONTRACT).write_text(json.dumps(made), encoding="utf-8")


def test_decision_model_loads_an_export_that_still_holds_the_image_encoder(tmp_path: Path) -> None:
    tiny_export(tmp_path / "full")
    model = decision.DecisionModel(tmp_path / "full", device="cpu")

    for question in ("w1 w2 w3", "w4 w5", "w6"):
        answer = model.predict(noul(question))
        assert len(answer["probabilities"]) == 2 and abs(sum(answer["probabilities"]) - 1) < 1e-6

    with pytest.raises(ValueError):
        model.predict(noul(" ".join(["w1"] * 200)))
