"""The training loop: its batching and schedule on any machine, and a run on a small random model.

The run needs torch, transformers (with Qwen3.5), tokenizers, peft and accelerate, and is skipped where
one is absent.
"""

from __future__ import annotations

import json
import random
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from torenia.training import train
from torenia.training.train.loop import tokenizer_and_contract


def example(i: int, group: str, sufficient: bool, length: int = 10) -> dict[str, Any]:
    p = 1.0 if sufficient else 0.0
    return dict(id=f"e{i}", group=group, subset="s", input_ids=[0] * length, probabilities=[1 - p, p])


def test_codebook_keeps_single_token_codes() -> None:
    single = {"A": 1, "B": 2, "C": 3, "AB": 9}
    codes, ids = train.codebook(lambda text: [single[text]] if text in single else [7, 8])
    assert (codes, ids) == (["A", "B", "C", "AB"], [1, 2, 3, 9])

    with pytest.raises(ValueError):
        train.codebook(lambda text: [1])  # every code would share one token


def test_schedule_and_validation_steps() -> None:
    factors = [train.learning_rate_factor(step, 216, 0.05) for step in range(216)]
    assert factors[0] == pytest.approx(0.1) and max(factors) == 1.0 and factors[9] == 1.0
    assert factors[-1] == pytest.approx(0.2 + 0.8 * (1 - 205 / 206))
    assert all(a >= b for a, b in zip(factors[10:], factors[11:], strict=False))

    assert train.validation_steps(216, 10) == {22, 44, 65, 87, 108, 130, 152, 173, 195, 216}
    assert train.validation_steps(3, 10) == {1, 2, 3}


def test_length_batches_use_every_record_once_and_repeat_for_a_seed() -> None:
    rows = [example(i, "g", True, length=i % 17 + 1) for i in range(301)]
    batches = train.length_batches(rows, 2, 42)

    assert sorted(r["id"] for b in batches for r in b) == sorted(r["id"] for r in rows)
    assert [len(b) for b in batches].count(1) == 1  # the last block of 128 holds an odd number
    assert batches == train.length_batches(rows, 2, 42) and batches != train.length_batches(rows, 2, 43)


def test_group_batches_pair_sufficient_with_insufficient() -> None:
    rows: list[dict[str, Any]] = []
    for g, (yes, no) in enumerate([(2, 5), (3, 3), (1, 0), (0, 2), (4, 1)]):
        rows += [example(len(rows) + k, f"g{g}", True) for k in range(yes)]
        rows += [example(len(rows) + k, f"g{g}", False) for k in range(no)]

    batches = train.group_batches(rows, 7)
    assert sorted(r["id"] for b in batches for r in b) == sorted(r["id"] for r in rows)

    mixed = [b for b in batches if len(b) == 2 and train.is_sufficient(b[0]) != train.is_sufficient(b[1])]
    assert sum(b[0]["group"] == b[1]["group"] for b in mixed) == 2 + 3 + 0 + 0 + 1

    # What is left in a group is paired inside it; only the odd ones out meet a record of another group.
    across = [b for b in batches if len(b) == 2 and b[0]["group"] != b[1]["group"]]
    assert len(across) <= 2 and batches == train.group_batches(rows, 7)


def test_shuffled_evidence_renumbers_and_keeps_the_original() -> None:
    inp: dict[str, Any] = dict(
        state=dict(question="q", evidence=[dict(number=i + 1, text=f"t{i}") for i in range(6)]),
        instructions="i",
        type="noul",
        options=[],
    )
    changed = train.shuffled_evidence(inp, random.Random(3))

    assert [e["number"] for e in changed["state"]["evidence"]] == [1, 2, 3, 4, 5, 6]
    assert sorted(e["text"] for e in changed["state"]["evidence"]) == [f"t{i}" for i in range(6)]
    assert [e["text"] for e in changed["state"]["evidence"]] != [f"t{i}" for i in range(6)]
    assert [e["text"] for e in inp["state"]["evidence"]] == [f"t{i}" for i in range(6)]


def test_checked_refuses_other_questions() -> None:
    good: dict[str, Any] = dict(
        id="r",
        input=dict(type="noul", options=[dict(label="false"), dict(label="true")]),
        target=dict(probabilities=[0.3, 0.7]),
    )
    assert train.checked(good) is good

    for bad in (
        dict(good, input=dict(type="unknown", options=good["input"]["options"])),
        dict(good, input=dict(type="noul", options=[dict(label="true"), dict(label="false")])),
        dict(good, target=dict(probabilities=[0.5, 0.6])),
    ):
        with pytest.raises(ValueError):
            train.checked(bad)


def tiny_base(directory: Path) -> None:
    """A small random Qwen3.5 model with a character-level tokenizer and a chat template."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    pytest.importorskip("peft")
    pytest.importorskip("accelerate")
    if not hasattr(transformers, "Qwen3_5ForConditionalGeneration"):
        pytest.skip("this transformers has no Qwen3.5")

    characters = ["[UNK]", "[PAD]", *train.LETTERS, *'abcdefghijklmnopqrstuvwxyz0123456789 {}[]":,._<>']
    vocabulary = {c: i for i, c in enumerate(characters)}
    core = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocabulary, unk_token="[UNK]"))
    core.pre_tokenizer = tokenizers.pre_tokenizers.Split(tokenizers.Regex("."), behavior="isolated")
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=core, unk_token="[UNK]", pad_token="[PAD]")
    tokenizer.chat_template = "{% for m in messages %}<{{ m.role }}>{{ m.content }}{% endfor %}{% if add_generation_prompt %}<answer>{% endif %}"

    text = dict(
        vocab_size=len(characters), hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=2,
        linear_num_value_heads=4,
    )  # fmt: skip
    vision = dict(depth=1, hidden_size=16, intermediate_size=32, num_heads=2, out_hidden_size=32)

    torch.manual_seed(0)
    model = transformers.Qwen3_5ForConditionalGeneration(
        transformers.Qwen3_5Config(text_config=text, vision_config=vision)
    )
    model.save_pretrained(directory)
    tokenizer.save_pretrained(directory)


def records(path: Path, groups: range) -> None:
    rows = []
    for g in groups:
        for k, sufficient in enumerate((True, False, False)):
            evidence = [dict(number=n + 1, text=f"fact {g} {n}") for n in range(3 if sufficient else 2)]
            rows.append(
                dict(
                    id=f"g{g}:{k}",
                    group_id=f"g{g}",
                    parent_id=f"g{g}",
                    subset="tiny",
                    input=dict(
                        state=dict(question=f"what is {g}", evidence=evidence),
                        instructions="is it enough",
                        type="noul",
                        options=[dict(label="false", description="no"), dict(label="true", description="yes")],
                    ),
                    target=dict(probabilities=[0.0, 1.0] if sufficient else [1.0, 0.0]),
                )
            )
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_a_run_trains_scores_and_exports(tmp_path: Path) -> None:
    from torenia import decision

    tiny_base(tmp_path / "base")
    records(tmp_path / "train.jsonl", range(8))
    records(tmp_path / "dev.jsonl", range(8, 11))

    recipe = train.Recipe(
        model_id=str(tmp_path / "base"), rank=4, alpha=8, learning_rate=5e-3, head_learning_rate=5e-3,
        gradient_accumulation=2, epochs=3, group_batches=True, pair_weight=1.0, pair_margin=2.0,
        shuffle_evidence=0.5, average_from=(0.5, 0.75),
    )  # fmt: skip
    summary = train.train(
        recipe, tmp_path / "train.jsonl", tmp_path / "dev.jsonl", tmp_path / "run",
        predict=[tmp_path / "dev.jsonl"], predict_at=[0.0, 0.5], export=True, device="cpu",
    )  # fmt: skip

    run = tmp_path / "run"
    assert summary["steps"] == 18 and summary["averaged_steps"] == dict(average50=9, average75=5)
    assert summary["scored_at_steps"] == [0, 9]
    assert all(len(b) == 2 for b in json.loads((run / "batch-ids.json").read_text()))

    # The exports decide like the model that was in memory, for the last step and for the average.
    dev = {r["id"]: r for r in map(json.loads, (tmp_path / "dev.jsonl").read_text().splitlines())}
    for tag, export in (("last", "export"), ("average50", "export-average50"), ("average75", "export-average75")):
        model = decision.DecisionModel(run / export, device="cpu")
        assert "vision_config" not in json.loads((run / export / "config.json").read_text())
        # The contract names the base model only: no name is made up for the export itself.
        assert "model_id" not in model.contract and model.contract["base"]["model_id"] == recipe.model_id

        for line in (run / f"dev.{tag}.pred.jsonl").read_text().splitlines():
            scored = json.loads(line)
            assert model.predict(dev[scored["id"]]["input"])["probabilities"][1] == pytest.approx(scored["p"], abs=1e-5)

    last = [json.loads(line)["p"] for line in (run / "dev.last.pred.jsonl").read_text().splitlines()]
    half = [json.loads(line)["p"] for line in (run / "dev.average50.pred.jsonl").read_text().splitlines()]
    quarter = [json.loads(line)["p"] for line in (run / "dev.average75.pred.jsonl").read_text().splitlines()]
    assert last != half and half != quarter

    # Scoring on the way moves the decisions and leaves the training as it is.
    before = [json.loads(line)["p"] for line in (run / "dev.step0.pred.jsonl").read_text().splitlines()]
    midway = [json.loads(line)["p"] for line in (run / "dev.step9.pred.jsonl").read_text().splitlines()]
    assert before != midway and midway != last
    plain = train.train(recipe, tmp_path / "train.jsonl", tmp_path / "dev.jsonl", tmp_path / "plain", device="cpu")
    assert (plain["loss_first"], plain["loss_last"]) == (summary["loss_first"], summary["loss_last"])

    with pytest.raises(ValueError):  # a record of the validation file must not be trained on
        train.train(recipe, tmp_path / "dev.jsonl", tmp_path / "dev.jsonl", tmp_path / "again", device="cpu")


def cli_recipe(*flags: str) -> train.Recipe:
    parser = train.build_parser()
    args = parser.parse_args(["--train", "train", "--validation", "dev", "--output", "run", *flags])
    train.check(parser, args)
    return train.recipe_of(args)


@pytest.mark.parametrize(
    "option,value",
    [
        ("--rank", "0"),
        ("--alpha", "-1"),
        ("--learning-rate", "0"),
        ("--learning-rate", "inf"),
        ("--head-learning-rate", "-1"),
        ("--lora-dropout", "1"),
        ("--pool-weight", "nan"),
        ("--max-length", "0"),
        ("--batch-size", "0"),
        ("--gradient-accumulation", "-1"),
    ],
)
def test_invalid_recipe(option: str, value: str) -> None:
    with pytest.raises(SystemExit):
        cli_recipe(option, value)


def test_microbatch_recipe() -> None:
    default = cli_recipe()
    assert (default.batch_size, default.gradient_accumulation) == (2, 8)
    recipe = cli_recipe("--batch-size", "8", "--gradient-accumulation", "2")
    assert (recipe.batch_size, recipe.gradient_accumulation) == (8, 2)
    with pytest.raises(SystemExit):
        cli_recipe("--batch-size", "8", "--group-batches")


def test_weighted_training_freezes_head_and_preserves_order(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    base = tmp_path / "base"
    tiny_base(base)
    paths = tmp_path / "train.jsonl", tmp_path / "dev.jsonl"
    records(paths[0], range(6))
    records(paths[1], range(6, 9))
    for path in paths:
        rows = [dict(r, metadata={"pool": "teacher"}) for r in map(json.loads, path.read_text().splitlines())]
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    assert cli_recipe() == train.Recipe()
    recipe = cli_recipe(
        "--model",
        str(base),
        "--rank",
        "16",
        "--alpha",
        "32",
        "--lora-dropout",
        "0.05",
        "--learning-rate",
        "5e-5",
        "--head-learning-rate",
        "0",
        "--max-length",
        "2048",
        "--pool-weight",
        "0.5",
        "--brier",
        "0.5",
    )
    assert (recipe.rank, recipe.alpha, recipe.learning_rate, recipe.max_length) == (16, 32, 5e-5, 2048)

    plain = replace(recipe, pool_weight=1)
    for run, settings in [("plain", plain), ("weighted", recipe)]:
        train.train(settings, *paths, tmp_path / run, device="cpu", max_steps=1)

    def read(run: str, name: str) -> Any:
        return json.loads((tmp_path / run / name).read_text())

    before, after = [read(run, "train-log.jsonl") for run in ("plain", "weighted")]
    assert after["learning_rates"] == [5e-5]
    assert after["loss"] == pytest.approx(before["loss"] * 0.5)
    assert read("weighted", "batch-ids.json") == read("plain", "batch-ids.json")
    assert after["validation_loss"] == pytest.approx(before["validation_loss"], rel=1e-3)

    tokenizer, ids, contract = tokenizer_and_contract(recipe)
    assert contract["max_input_tokens"] == 2048
    model, _ = train.build_model(recipe, ids, "cpu")
    assert not model.head.weight.requires_grad
    assert model.backbone.peft_config["default"].lora_dropout == 0.05
    head = torch.load(tmp_path / "weighted/checkpoint/head.pt", weights_only=True)
    assert torch.equal(head["weight"], model.head.weight)
    for row in rows:
        row["metadata"]["loss_weight"] = 2
    original = list(map(json.loads, paths[0].read_text().splitlines()))
    for row in original:
        row["metadata"]["loss_weight"] = 2
    paths[0].write_text("".join(json.dumps(r) + "\n" for r in original))
    train.train(recipe, *paths, tmp_path / "combined", device="cpu", max_steps=1)
    assert read("combined", "train-log.jsonl")["loss"] == pytest.approx(before["loss"])
    assert read("combined", "batch-ids.json") == read("plain", "batch-ids.json")
    del rows[0]["metadata"]
    examples, _ = train.tokenize(rows[:2], tokenizer, contract, 2048)
    assert [e["pooled"] for e in examples] == [False, True]
    assert [e["loss_weight"] for e in examples] == [1, 2]
    for invalid in (True, "0", -1, float("nan"), float("inf"), None):
        rows[1]["metadata"]["loss_weight"] = invalid
        with pytest.raises(ValueError, match="loss_weight"):
            train.tokenize(rows[:2], tokenizer, contract, 2048)


def test_masked_records_keep_the_schedule() -> None:
    recipe = train.Recipe(batch_size=2, gradient_accumulation=1)
    data = [dict(example(i, "g", True), input={"type": "noul"}) for i in range(8)]
    batches, steps = train.plan(data, recipe, None)
    for row in batches[0]:
        row["loss_weight"] = 0
    assert train.plan(data, recipe, None) == (batches, steps)
    with pytest.raises(ValueError, match="positive"):
        train.plan(data, recipe, 1)
    with pytest.raises(ValueError, match="pair loss"):
        train.plan(data, replace(recipe, pair_weight=1), None)


def test_mask_cuts_gradients_and_preserves_denominator() -> None:
    torch = pytest.importorskip("torch")
    from torenia.training.losses import make_loss

    logits = torch.zeros((2, 2), requires_grad=True)
    target = torch.eye(2)
    options = target.bool() | True
    loss = make_loss(0.5)
    full, _ = loss(logits, target, options)
    masked, _ = loss(logits, target, options, torch.tensor([0, 1]))
    a = torch.autograd.grad(full, logits)[0]
    b = torch.autograd.grad(masked, logits)[0]
    assert torch.equal(b[0], torch.zeros_like(b[0]))
    assert torch.equal(b[1], a[1]) and b[1].abs().sum() > 0


def test_mixed_decisions(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from torenia import decision

    tiny_base(tmp_path / "base")
    inputs = []
    for split in ("train", "dev"):
        path = tmp_path / split
        records(path, range(1) if split == "train" else range(1, 2))
        inputs = list(map(json.loads, path.read_text().splitlines()))
        for n, kind in [(3, "choice"), (4, "score")]:
            row = inputs[n - 2]
            row["input"].update(type=kind, options=[dict(label=str(k), description=str(k), value=k) for k in range(n)])
            row["target"]["probabilities"] = [0.0] * (n - 1) + [1.0]
        path.write_text("".join(json.dumps(r) + "\n" for r in inputs))
    recipe = train.Recipe(model_id=str(tmp_path / "base"), batch_size=3, brier=0.5, head_learning_rate=0)
    tok, _, contract = tokenizer_and_contract(recipe)
    examples, _ = train.tokenize(inputs, tok, contract, 2048)
    batch = train.collate(examples, 0, "cpu")
    assert batch["options"].sum(-1).tolist() == [2, 3, 4]
    assert torch.equal(batch["target"].sum(-1), torch.ones(3))
    with pytest.raises(ValueError, match="require noul"):
        train.plan(examples, replace(recipe, group_batches=True), None)
    for bad in ([0.5, 0.5], [1.0, 0.0, 0.0, float("nan")]):
        with pytest.raises(ValueError):
            train.checked(dict(inputs[-1], target=dict(probabilities=bad)))
    output = tmp_path / "run"
    train.train(
        recipe, tmp_path / "train", tmp_path / "dev", output, device="cpu", export=True, predict=[tmp_path / "dev"]
    )
    model = decision.DecisionModel(output / "export", device="cpu")
    for row, result in zip(
        inputs, map(json.loads, (output / "dev.last.pred.jsonl").read_text().splitlines()), strict=True
    ):
        expected = model.predict(row["input"])["probabilities"]
        if row["input"]["type"] == "noul":
            assert result["p"] == pytest.approx(expected[1], abs=1e-5)
        else:
            assert result["probabilities"] == pytest.approx(expected, abs=1e-5)


def test_server_probability_order(monkeypatch: pytest.MonkeyPatch) -> None:
    from io import BytesIO

    from torenia.evaluation import predict

    def reply(*args: Any, **kwargs: Any) -> BytesIO:
        return BytesIO(b'{"answers":{"q":{"probabilities":{"a":0.1,"b":0.9}}}}')

    monkeypatch.setattr(predict, "urlopen", reply)
    options = [dict(label=k, description=k) for k in ("b", "a")]
    row = dict(input=dict(state={}, instructions="choose", type="choice", options=options))
    assert predict.ask("http://localhost", row) == [0.9, 0.1]
    row["input"]["type"] = "score"
    with pytest.raises(ValueError, match="numbered"):
        predict.ask("http://localhost", row)
