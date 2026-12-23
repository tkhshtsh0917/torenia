# Train the decision model

Training needs one GPU and the `train` dependency group (`uv sync --locked --group train`). The input is a
records file made by `torenia records` from accepted, shaped rows, and a records file of a separate split for
validation.

## The default recipe

The recipe is four runs of the default settings that differ only in the seed, averaged in weight space. The
released model, [torenia-4B](https://huggingface.co/tkhshtsh0917/torenia-4B/tree/19092b78bdeb9eefab055e9299c4afcca84ee799), uses these settings and this average
on a larger training set, which its model card describes and this repository does not build:

```bash
for seed in 42 7 1 2; do
  uv run torenia train --train train.records.jsonl --validation dev.records.jsonl \
      --output runs/main-s$seed --seed $seed --average-from 0.75 --export
done
uv run torenia average --exports runs/main-s{42,7,1,2}/export --output runs/main-soup
```

The average takes each seed's `export/`, the model at its last step; `export-average75/` is written for
comparison and not used.

The default recipe is a LoRA of rank 32 (alpha 64) on every projection of the Qwen3.5-4B language model, and a
head over the candidate codes that starts as the base model's output rows of those tokens. Learning rate
1e-4 for both, batch 2 with 8 steps of accumulation, one epoch, inputs up to 8,192 tokens. On one RTX PRO 6000
(96 GB) a run of 2,312 records takes about 11 minutes and peaks at about 35 GiB.

`--average-from 0.75` averages the weight change over the last quarter of the steps and scores and exports
that average next to the last step. `--export` writes the text-only export that `torenia average` and
`torenia export gguf` read; see [export](export.md).

## Adjusting the recipe

`--batch-size` sets the number of training examples per microbatch. `--gradient-accumulation` sets how many
microbatches contribute to each optimizer step. The last step can be shorter. For example, `--batch-size 8
--gradient-accumulation 2` keeps the default of 16 examples per full step. Changing the microbatch size can
change example order, padding and memory use. Keep both settings fixed when comparing targets. The paired
sampler (`--group-batches`) requires a batch size of 2.

`--learning-rate` sets the LoRA rate. Use `--rank`, `--alpha` and `--lora-dropout` to change its rank,
scaling numerator and dropout probability (defaults 32, 64 and 0). The candidate head has a separate
`--head-learning-rate` (default 1e-4). Set it to 0 to freeze the initial code rows during training.
`--max-length` sets the input token limit for training, scoring and the export. The run records which
overlong inputs it excluded.

`--pool-weight 0.5` halves the cross entropy and Brier contributions of training records whose metadata
contains the key `pool`. Other rows keep weight 1. Each term is averaged over the number of rows, including
when only one row remains in a batch. The default weight is 1 for all rows. Validation always reports
unweighted cross entropy. The optional pair term is independent of these row weights.

For controlled ablations, set a finite, nonnegative `metadata.loss_weight` on individual training records.
It defaults to 1 and multiplies the pool weight. Zero suppresses both loss terms while keeping the record
in the batch, the denominator, and the step schedule. An entire zero-weight step still advances AdamW.
At least one scheduled record must have positive weight. Disable pair loss when using nonunit record
weights. Validation and predictions ignore these multipliers.

## What a run writes

- `config.json`, `data-receipt.json`, `implementation-receipt.json`: the recipe, the hashes of the data, and
  the hash of the code. `predict-receipt.json`: the records of each `--predict` file left out for being over the
  length limit (none, normally).
- `train-log.jsonl`, `validation-history.json`, `summary.json`: the loss per step, the validation loss, and the
  totals.
- `checkpoint/` and `checkpoint-hashes.json`: the last step's adapter and head.
- `<records>.<tag>.pred.jsonl` for every file given to `--predict`: the probability per record, for the last
  step (`last`) and the average (`average75`).
- `export/` and `export-average75/` with `--export`.

An output directory that exists is refused; a run never writes over another.

## Options that change one thing each

`--group-batches` (both records of a batch from one constructed setting), `--pair-weight` and `--pair-margin`
(a hinge on the gap between the two records' logits), `--shuffle-evidence` (train some records with the
evidence in another order) and `--brier` (a Brier term in the loss) are off by default and off in the published
recipe. `torenia train --help` lists every option.

## Mixing decision types

A records file may mix `noul`, `choice` and `score`. Each target distribution follows the input
option order. Use at least two distinct labels, with at most ten numeric levels for a score.
When varying the order of choices in the data, permute their target probabilities with them.
Keep score levels in order and use `false`, `true` for noul. The loss masks padding separately
for each record. Group batching and the pair loss require an all-noul training set.

The training command's `--predict` files give `id` and an ordered `probabilities` vector for
choice and score. For noul they keep `id`, `p` (true) and `z` (the logit gap).
