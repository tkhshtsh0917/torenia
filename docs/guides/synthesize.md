# Make the synthetic data

Every training row is synthetic, about fictional entities. A program draws a setting (entities, facts and
values), self-hosted open-weight models write the question and the evidence from it, and the label comes from
the construction, not from a model's judgment. `scripts/synthesize_split.sh` runs one split end to end on a
GPU machine with vLLM; the steps are below.

The steps that run a model (`synth evidence`, `synth verify`, `synth instructions`) need vLLM, which this
repository does not pin: install torenia into the GPU machine's vLLM environment from the checkout
(`pip install -e .`) and run them there without `uv run`. Each run's `manifest.json` records the model, its
revision and the options (`synth evidence` also the versions of vLLM, PyTorch and Transformers); pin each model
with `--revision`. The model card lists the models, revisions and options of the released model's data.

## 1. Settings

```bash
uv run torenia synth settings --seed train --count 600 --domains 施設 交通 製品 組織 イベント 出版 建造物 商品 教育機関 製品系列 \
    --bridge 0.22 --document 0.12 --comparison 0.5 --near-misses --direct --people --question-styles --mirror \
    --output settings.jsonl
uv run torenia synth twins --input settings.jsonl --output settings.twinned.jsonl
```

A setting fixes a question type (single fact, several facts, a bridge through a second entity, or a
comparison), the facts that answer it, and the contrasts that make a state fall short: a missing requirement,
a near-miss entity or attribute, a value for another time or condition, a contradiction, a correction. The fixed
words (entity types, attribute names) come from tables the maintainer has read and approved
([vocabulary](../vocabulary.md)); `torenia synth vocabulary --check` stops if they changed. A twin asks another
question over the same snippets, so that the snippets alone cannot give the label away.

## 2. Evidence

```bash
torenia synth evidence --input settings.twinned.jsonl --model google/gemma-4-26B-A4B-it --revision <commit> \
    --quantization none --max-model-len 8192 --max-new-tokens 4096 --output gen
```

The generator writes the question and the snippets that carry the facts. Each snippet is checked mechanically: it states its
fact and value, and nothing that would change the label. A run resumes where it stopped, and refuses to
continue with another model or settings file.

## 3. States, verification and acceptance

```bash
uv run torenia synth states --policy pairs --settings settings.twinned.jsonl --generations gen --output states.jsonl
torenia synth verify --input states.verifier.jsonl --model Qwen/Qwen3.8-27B --max-new-tokens 2048 --output ver-qwen
torenia synth verify --input states.verifier.jsonl --model thinkingmachines/Inkling-2-Mini --max-new-tokens 2048 --output ver-inkling
uv run torenia synth accept --rule constructed --split train --states states.jsonl --settings settings.twinned.jsonl \
    --verifier ver-qwen --verifier ver-inkling --output rows.jsonl
```

States come in pairs that differ in one contrast, one sufficient and one not. Two verifiers judge every state
blind. With `--rule constructed`, a state built as sufficient that every verifier says must search on is set
aside with its pair or square (`rows.boundary.jsonl`), and the rest keep the constructed label.
A generator never verifies its own text.

## 4. Shapes of real search results

```bash
uv run torenia synth shape --input rows.jsonl --seed shape-train --output rows.shaped.jsonl
```

This gives the evidence the surface of real results (site names, titles, boilerplate, truncation) without
changing what it states.

## 5. Checks before training

```bash
uv run torenia check overlap --split train train/rows.jsonl --split dev dev/rows.jsonl
uv run torenia check shortcuts --train train/rows.jsonl --test dev/rows.jsonl --gate 0.55
```

The first exits with an error if the splits share a contrast group or an evidence text, and prints the shared
entity names and questions for the record (names are built from the same parts in every split). The second
asks how much simple rules and a character n-gram model already get right, and with `--gate` exits with an
error when something that should say nothing about the label predicts it: the number of pieces, the question
alone or the kind of question above an AUC of 0.55, or the evidence alone above a looser bound.

## 6. Wordings of the questions

```bash
torenia synth instructions --model google/gemma-4-26B-A4B-it --revision <commit> --tag train --output instr-train
```

The decision model reads an instruction and two criteria with every state. A generator writes several
wordings of each question; the run checks their form and writes `review.md` for a person to read before they
are used. Use another writer for the evaluation splits than for training, as for the evidence, so that a model
is evaluated on wordings it has not seen.

## 7. Records

```bash
uv run torenia records --rows rows.shaped.jsonl --instructions instr-train/instructions.jsonl --polarity direct \
    --output train.records.jsonl
```

Each record is one question about one state, with a wording drawn for it. `--polarity all` also asks the main
question the other way round (must the search go on?), and `--requirements one` or `all` adds questions about
single requirements. Without `--instructions`, `torenia records` uses torenia's reference wording, which is
for diagnostics and never for training. Then [train](train.md).
