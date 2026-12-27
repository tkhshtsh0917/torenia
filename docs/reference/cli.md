# Commands

Every step is one command of `torenia`. This page is written from the commands' own `--help`
(`scripts/cli_reference.py`); `torenia <command> --help` prints the same.

No command overwrites a file: an output that exists is refused before any work is done. `synth evidence`,
`synth verify` and `research` continue a matching run. `synth vocabulary` writes the sheet and
the approval it is asked to write.

## `torenia synth settings`

Draw fictional settings.

```text
usage: torenia synth settings [-h] --seed SEED --count COUNT [--start START] --output OUTPUT
                              [--domains {施設,交通,製品,組織,イベント,出版,制度,建造物,商品,教育機関,製品系列} [{施設,交通,製品,組織,イベント,出版,制度,建造物,商品,教育機関,製品系列} ...]]
                              [--bridge BRIDGE] [--comparison COMPARISON] [--variants VARIANTS]
                              [--document DOCUMENT] [--near-misses] [--mirror] [--question-styles]
                              [--people] [--direct]
                              [--only {施設,交通,製品,組織,イベント,出版,制度,建造物,商品,教育機関,製品系列} [{施設,交通,製品,組織,イベント,出版,制度,建造物,商品,教育機関,製品系列} ...]]
                              [--only-kinds {single,multi,compare,bridge} [{single,multi,compare,bridge} ...]]

Programmatic settings for synthetic sufficiency states (synthesis step 1).

A setting fixes everything that decides a label before any model writes text:
fictional entities, facts (entity, attribute, qualifier, value), which facts the
question requires, and which facts each evidence snippet must carry. Labels are
later derived from these assignments, never from a model's judgement.

Every fact role is explicit:
  support     satisfies one requirement exactly
  near_miss   looks like a requirement but differs in attribute, qualifier or entity, or states the
              value without the qualifier the question asks for (qualifier_dropped)
  conflict    same requirement as a support fact, different value
  correction  states the support value and says explicitly that the conflict value was corrected to it
  irrelevant  a true-looking fact that no requirement asks for
  variant     compare settings: a second value for one entity that does not change which is larger

Three forms of setting:
  classic   the entities are named in the question (single, multi, compare)
  bridge    the question names A only and asks for an attribute of the entity that a
            relation of A points to (「Aの運営元の従業員数」). r1 is the link, r2 the attribute; r2 holds
            only when the link is also shown.
  document  a classic single or multi setting whose main-entity facts are paragraphs of
            one long article, written in one piece. Removing a paragraph gives the contrast.

A setting is a pure function of its seed. Every draw from a random stream happens in a fixed order, so
do not reorder the calls on `rng`: the settings of earlier seeds would change.

    uv run torenia synth settings --seed pilot --count 60 --bridge 0.25 --document 0.25 --output settings.jsonl

options:
  -h, --help            show this help message and exit
  --seed SEED           base seed; one per split family
  --count COUNT
  --start START
  --output OUTPUT
  --domains {施設,交通,製品,組織,イベント,出版,制度,建造物,商品,教育機関,製品系列} [{施設,交通,製品,組織,イベント,出版,制度,建造物,商品,教育機関,製品系列} ...]
                        domains to draw from; leave held-out domains out of train, dev and calib
  --bridge BRIDGE       share of bridge (two-step) settings
  --comparison COMPARISON
                        share of compare settings that also state which entity is larger, without
                        numbers
  --variants VARIANTS   share of compare settings that also get a second value for one entity
                        which does not change the answer
  --document DOCUMENT   share of settings laid out as one long article; compare settings stay
                        classic
  --near-misses         give each requirement every kind of near miss it can have, each in a
                        snippet of its own
  --mirror              in half of the cases ask what is elsewhere a near miss: a neighbouring
                        attribute, a related entity
  --question-styles     draw how each question is worded: polite, short and plain, typed into a
                        search box, spoken
  --people              each domain also has an attribute whose value is a person, so that some
                        questions ask 誰
  --direct              bridge settings also get a snippet that states the answer in the
                        question's own words
  --only {施設,交通,製品,組織,イベント,出版,制度,建造物,商品,教育機関,製品系列} [{施設,交通,製品,組織,イベント,出版,制度,建造物,商品,教育機関,製品系列} ...]
                        keep only settings of these domains (the others still serve as outsiders)
  --only-kinds {single,multi,compare,bridge} [{single,multi,compare,bridge} ...]
                        keep only settings of these kinds; the indices of the kept settings do not
                        change
```

## `torenia synth twins`

Give settings a twin: the same snippets under another question.

```text
usage: torenia synth twins [-h] --input INPUT --output OUTPUT

Give settings a twin: the same snippets under another question.

A state without the answer shows one support fewer than its partner, so a reader of the evidence alone
could tell the two apart without the question, even with every other measure taken. A twin removes
that. It asks what the first setting uses as a near miss, so the two questions and two sets of evidence
form a square:

                      evidence with S    evidence with N
    question of A     sufficient         insufficient
    question of A~t   insufficient       sufficient

Each set of evidence is seen once with either label, and so is each question. The snippets of a twin are
those of its setting, word for word: the generator writes one more question and nothing else.

Two kinds of twin:

  swap   the twin asks the near miss N in place of the answer S: a neighbouring attribute, another
         condition, and for a question with one requirement also a sibling entity or a related entity.
  named  for a bridge: the twin names B and asks its attribute directly (「富士山の標高は？」). A snippet that
         answers in the question's words (「日本で最も高い山の標高は…」) answers the bridge and not the twin; the
         fact about B alone answers the twin and not the bridge.

    uv run torenia synth twins --input settings.jsonl --output settings.twinned.jsonl

In a long article the twin asks what another paragraph states, and the square shows the article without one
paragraph or the other. Compare settings, and settings where nothing can be exchanged, are passed on without
a twin.

options:
  -h, --help       show this help message and exit
  --input INPUT    settings of torenia.synth.settings
  --output OUTPUT
```

## `torenia synth evidence`

Have a generator model write the question and snippets.

```text
usage: torenia synth evidence [-h] --input INPUT --model
                              {google/gemma-4-26B-A4B-it,Qwen/Qwen3.8-27B} [--revision REVISION]
                              --output OUTPUT [--limit LIMIT] [--temperature TEMPERATURE]
                              [--top-p TOP_P] [--max-model-len MAX_MODEL_LEN]
                              [--max-new-tokens MAX_NEW_TOKENS] [--max-num-seqs MAX_NUM_SEQS]
                              [--chunk CHUNK] [--repairs REPAIRS]
                              [--quantization {mxfp4-w4a16,none}]
                              [--speculative-config SPECULATIVE_CONFIG]
                              [--attention-backend ATTENTION_BACKEND]
                              [--allow-unapproved-vocabulary]

Have a generator model write the question and evidence snippets for each setting (synthesis step 2).

The model only writes surface text. Every value it must state is fixed by the setting,
and `check` verifies with string matching that each snippet states its assigned facts
and nothing numeric or nominal from the other facts. Output is forced into a JSON
schema with vLLM structured outputs, so no fence stripping is needed.

    uv run torenia synth evidence --input settings.jsonl --model google/gemma-4-26B-A4B-it \
        --revision 4d7ae4984b7db7de8f8457170b3f1a419ee76d52 --max-num-seqs 64 --output runs/gen

options:
  -h, --help            show this help message and exit
  --input INPUT
  --model {google/gemma-4-26B-A4B-it,Qwen/Qwen3.8-27B}
  --revision REVISION
  --output OUTPUT
  --limit LIMIT
  --temperature TEMPERATURE
  --top-p TOP_P
  --max-model-len MAX_MODEL_LEN
  --max-new-tokens MAX_NEW_TOKENS
  --max-num-seqs MAX_NUM_SEQS
  --chunk CHUNK
  --repairs REPAIRS     rewrite attempts for snippets that fail the check
  --quantization {mxfp4-w4a16,none}
                        mxfp4-w4a16 fits a 27B model on a 24 GB GPU; none keeps bf16 weights
  --speculative-config SPECULATIVE_CONFIG
                        JSON for vLLM speculative decoding, e.g. MTP
  --attention-backend ATTENTION_BACKEND
                        vLLM attention backend, e.g. FLASHINFER or TRITON_ATTN
  --allow-unapproved-vocabulary
                        for pilots only: the output must not become training data
```

## `torenia synth states`

Build the states and their labels from the written settings.

```text
usage: torenia synth states [-h] --settings SETTINGS --generations GENERATIONS --output OUTPUT
                            [--policy {kinds,pairs}]

Build labeled evidence states from generated settings (synthesis step 3).

Each setting yields a group of states that differ only in which snippets are shown.
The label follows from the snippet roles fixed by the setting, never from a model:

  sufficient    every requirement has its support (or correction) snippet and every conflicting value
                shown is settled by a correction snippet for that requirement
  ambiguous     every requirement is supported but a conflict snippet gives another value, unsettled
  insufficient  at least one requirement has no support or correction snippet

Contrasts are count-matched where possible (a missing support is replaced, not dropped), and
supported states also appear with near-miss decoys, so neither the number of snippets nor the
presence of a decoy reveals the label. The command's report says how far such shortcuts still get.

Bridge settings (`torenia-setting-v3`) use the same states: `r1` is the link from A to B and `r2` the attribute
of B, so a missing `r1` shows B's attribute without anything saying that B is the entity asked about.
Document settings show one long article, and the states differ in which paragraphs it keeps.

`--policy pairs` builds the states in pairs instead: two states of the same size, with the same pieces in
the same places except one, and opposite labels. With one state per contrast kind the number of pieces alone
gives the label away; with pairs, every size has as many sufficient states as insufficient ones.

The states of a setting are a pure function of its seed. Do not reorder the calls on `rng`.

    uv run torenia synth states --settings settings.jsonl --generations runs/gen --output states.jsonl

options:
  -h, --help            show this help message and exit
  --settings SETTINGS
  --generations GENERATIONS
                        output directory of torenia.synth.evidence
  --output OUTPUT
  --policy {kinds,pairs}
                        kinds: one state per contrast kind. pairs: same-size pairs of states with
                        opposite labels
```

## `torenia synth verify`

Have a verifier model judge the states blind.

```text
usage: torenia synth verify [-h] --input INPUT --model
                            {google/gemma-4-26B-A4B-it,Qwen/Qwen3.8-27B,thinkingmachines/Inkling-2-Mini}
                            [--revision REVISION] --output OUTPUT [--limit LIMIT]
                            [--quantization {none,fp8,mxfp4-w4a16}] [--dtype DTYPE]
                            [--max-model-len MAX_MODEL_LEN] [--max-new-tokens MAX_NEW_TOKENS]
                            [--gpu-memory-utilization GPU_MEMORY_UTILIZATION] [--chunk CHUNK]
                            [--max-num-seqs MAX_NUM_SEQS] [--enforce-eager]
                            [--instruction {base,corrections}]
                            [--speculative-config SPECULATIVE_CONFIG]
                            [--attention-backend ATTENTION_BACKEND]

Have a verifier model judge the states blind, with vLLM (synthesis step 4).

The verifier reads the question and the shown evidence, without roles or labels, and answers with a
label and the passages it relies on. A program checks that every quoted passage exists in the source
it is assigned to. torenia.synth.accept then decides which states to keep.

Generation is batched through vLLM's offline engine. Completed IDs are appended chunk by chunk, so an
interrupted run resumes where it stopped.

    uv run torenia synth verify --input states.verifier.jsonl --model Qwen/Qwen3.8-27B \
        --revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0 --instruction corrections --output runs/ver-qwen

options:
  -h, --help            show this help message and exit
  --input INPUT         the *.verifier.jsonl of torenia.synth.states
  --model {google/gemma-4-26B-A4B-it,Qwen/Qwen3.8-27B,thinkingmachines/Inkling-2-Mini}
  --revision REVISION
  --output OUTPUT
  --limit LIMIT
  --quantization {none,fp8,mxfp4-w4a16}
  --dtype DTYPE
  --max-model-len MAX_MODEL_LEN
  --max-new-tokens MAX_NEW_TOKENS
  --gpu-memory-utilization GPU_MEMORY_UTILIZATION
  --chunk CHUNK
  --max-num-seqs MAX_NUM_SEQS
  --enforce-eager
  --instruction {base,corrections}
                        the verifier's instruction; corrections also accepts a value the source
                        itself corrects
  --speculative-config SPECULATIVE_CONFIG
                        JSON for vLLM speculative decoding, e.g. MTP or DSpark
  --attention-backend ATTENTION_BACKEND
                        vLLM attention backend, e.g. FLASHINFER or TRITON_ATTN
```

## `torenia synth accept`

Keep the states the verifiers do not overturn.

```text
usage: torenia synth accept [-h] --states STATES --verifier VERIFIER --settings SETTINGS --split
                            SPLIT [--rule {agree,constructed}] --output OUTPUT

Keep the states whose constructed label every verifier confirms (synthesis step 4).

torenia trains a stop-or-search decision, so agreement is judged on that binary: a verifier
confirms a state when it says sufficient exactly when the construction says sufficient.
States a verifier contradicts, or answers in an invalid form, go to a boundary file
instead of being dropped, so they can be inspected and spot-checked first.

    uv run torenia synth accept --states states.jsonl --settings settings.jsonl --split train \
        --verifier runs/ver-a --verifier runs/ver-b --rule constructed --output train.jsonl

With `--rule constructed` the constructed label is kept, and the verifiers only point at defects. A stricter
rule that sets aside every state a verifier doubts removes mostly states that lack a condition or hold an
open conflict, which are the states the model most needs; the construction is usually right there. The
defects a verifier finds, such as a question that asks another attribute than its setting, are caught
before the verifiers (torenia.synth.evidence, torenia.synth.states). So a state built as sufficient is set aside only when every verifier says the search
must go on. A pair of states is kept or set aside together, so that every size keeps as many sufficient
states as insufficient ones; so are the four states of a square (torenia.synth.twins). The verdicts are
recorded in every row.

options:
  -h, --help            show this help message and exit
  --states STATES       torenia.synth.states output (the .verifier.jsonl beside it)
  --verifier VERIFIER   torenia.synth.verify output directory
  --settings SETTINGS   the settings the states were built from
  --split SPLIT
  --rule {agree,constructed}
                        agree: every verifier confirms the label. constructed: the label stands
                        unless every verifier doubts a sufficient state; pairs stay together
  --output OUTPUT       accepted rows; boundary rows go to *.boundary.jsonl
```

## `torenia synth shape`

Give the evidence the shapes real search results have.

```text
usage: torenia synth shape [-h] --input INPUT --seed SEED --output OUTPUT

Give the evidence of accepted rows the shapes that real search results have.

The generator writes tidy paragraphs: whole sentences, a headline, a site name. Real search results do
not look like that: many pieces end in the middle of a sentence, most have line breaks, some have no
title, the source is a host name, and encyclopedia pages come with `# heading` lines and `- ` list items. A model
trained on tidy text has to cope with all of that at once on its first real search.

This step rewrites the form of each piece and nothing else:

- The sentences that hold a piece's assigned facts are kept whole. Only other sentences are cut short.
- What is added (line breaks, heading and list marks, lines such as 「関連記事」) states nothing.
- The shape of a piece is drawn from the seed, the setting and the snippet, never from its role or the
  label, so the two states of a pair show a shared piece in the same shape.
- After shaping, every assigned string must still be there; otherwise the piece keeps its text.

    uv run torenia synth shape --input train.jsonl --seed shape --output train.shaped.jsonl

Rows of long articles (document settings) only get the host name.

options:
  -h, --help       show this help message and exit
  --input INPUT    rows of torenia.synth.accept (torenia-row-v1)
  --seed SEED
  --output OUTPUT
```

## `torenia synth instructions`

Have a generator model word the questions.

```text
usage: torenia synth instructions [-h] --model {google/gemma-4-26B-A4B-it,Qwen/Qwen3.8-27B}
                                  [--revision REVISION] --tag TAG [--spec {base,rules}] --output
                                  OUTPUT [--sufficient SUFFICIENT] [--reversed REVERSED]
                                  [--requirement REQUIREMENT] [--temperature TEMPERATURE]
                                  [--attention-backend ATTENTION_BACKEND] [--dry-run]

Have a generator model write the instruction and criteria texts of the decision questions.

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

    uv run torenia synth instructions --model google/gemma-4-26B-A4B-it --revision ... --tag train \
        --output runs/instr-train
    uv run torenia synth instructions --dry-run --model google/gemma-4-26B-A4B-it --tag train --output /tmp/x

options:
  -h, --help            show this help message and exit
  --model {google/gemma-4-26B-A4B-it,Qwen/Qwen3.8-27B}
  --revision REVISION
  --tag TAG             prefix of the variant IDs, e.g. train or eval
  --spec {base,rules}   rules: with the decision rules
  --output OUTPUT
  --sufficient SUFFICIENT
  --reversed REVERSED
  --requirement REQUIREMENT
  --temperature TEMPERATURE
  --attention-backend ATTENTION_BACKEND
  --dry-run             print the prompts and stop
```

## `torenia synth vocabulary`

Write, approve or check the vocabulary tables.

```text
usage: torenia synth vocabulary [-h] (--sheet SHEET | --approve | --check)

The words that torenia.synth.settings puts into training text, as one sheet for the maintainer to approve.

Evidence and questions are written by the generator models, but the names of domains, attributes,
qualifiers, relations, places and sites come from tables in torenia.synth.settings, and those tables were
written by a coding agent. They may be used only after the maintainer has read and approved them. This
package prints the tables as a sheet, records an approval against their hash, and lets
torenia.synth.evidence refuse to run on tables that changed since.

    uv run torenia synth vocabulary --sheet docs/vocabulary.md   # write the sheet
    uv run torenia synth vocabulary --approve                    # the maintainer runs this after reading it
    uv run torenia synth vocabulary --check                      # exit 1 when the tables are not approved

options:
  -h, --help     show this help message and exit
  --sheet SHEET  write the sheet to this path
  --approve      record that the maintainer has read and approved the current tables
  --check
```

## `torenia check overlap`

Check that splits share no contrast group or evidence text.

```text
usage: torenia check overlap [-h] --split NAME [FILE ...]

Count what the splits share: groups, questions, evidence texts, titles and entity names.

Splits are separated by the seed of their settings, so a contrast group never crosses a split. Names
are built from the same parts in every split, so entity names, and now and then a whole question, do
repeat; the facts behind them are drawn again. A shared group or a shared evidence text would be a leak:
the script exits with 1 when it finds one. The other counts are printed for the record.

    uv run torenia check overlap --split train train.jsonl --split dev dev.jsonl

options:
  -h, --help            show this help message and exit
  --split NAME [FILE ...]
                        a split name followed by its row files (torenia.synth.accept output)
```

## `torenia check shortcuts`

Check that nothing but the evidence tells the label.

```text
usage: torenia check shortcuts [-h] --train TRAIN --test TEST [--gate GATE]

How much of the stop decision do surface rules and a linear text model already get right?

A diagnostic for accepted rows (torenia.synth.accept output), run on CPU. If string matching reaches the
accuracy of the trained model, the rows test string matching rather than sufficiency.

- verbatim: stop when every requirement's key, attribute and qualifier appear verbatim in one snippet.
- verbatim_unique: as verbatim, and no requirement is matched by two snippets (a conflict shows up as a
  second snippet with the same three strings).
- char_ngram_lr: a character 2-4-gram TF-IDF logistic regression trained on one split, tested on another.
  `question+evidence` sees everything the model sees; `evidence_only` cannot know what was asked.

The gates ask the same of four things that should say nothing about the label: the number of pieces, the
evidence without the question, the question without the evidence, and the kind of question. Each is scored
by the AUC it reaches on the test rows (0.5 is chance). Data built with one state per contrast kind fails
this: the number of pieces alone tells the label. With `--gate 0.55` the command exits with an error when
one of them is above that, so that such data is not trained on.

The evidence alone has a looser bound (0.60): a state without the answer shows one support fewer and one
other piece more, and even pairs with mirrored roles keep some of that. Twins (torenia.synth.twins) show
each set of evidence under two questions, once with either label, and remove most of it; what is left comes
from the pairs that no twin can form.

The rules read each requirement's strings from the setting, but every one of those strings is also
written in the question, so a model could extract them itself.

    uv run torenia check shortcuts --train train.jsonl --test dev.jsonl [--gate 0.55]

options:
  -h, --help     show this help message and exit
  --train TRAIN
  --test TEST
  --gate GATE    exit with an error when a gate's AUC is above this (0.55); the evidence alone may
                 reach 0.6
```

## `torenia records`

Turn accepted rows into training and evaluation records.

```text
usage: torenia records [-h] --rows ROWS [ROWS ...] --output OUTPUT [--instructions INSTRUCTIONS]
                       [--requirements {all,one}] [--polarity {direct,reversed,all}]
                       [--exclude-kinds EXCLUDE_KINDS]

Convert accepted torenia rows (torenia-row-v1) into training and evaluation records.

A record follows the input that saihai's training code renders with the
`saihai-pplx-json-v1` protocol, so the same question can later be sent to
llama.cpp's `/v1/systemone` without any change.

The main question is one noul: true means the evidence already answers every
requirement of the question, so the agent can stop searching. Insufficient and
ambiguous (conflicting) states are both false.

Options:
- `--instructions`: the instruction and criteria texts come from a file written by a generator model
  (torenia.synth.instructions), one variant per record, chosen by a hash of the record ID. A variant
  marked `reversed` asks the opposite question (must the search go on?), and its target is flipped.
  Without the file the fixed texts below are used; those are for diagnostics only, not for training data.
- `--requirements all|one`: more noul records on the same state, asking whether one requirement of the
  question is backed by the evidence. `all` asks every requirement, `one` a single requirement per row
  (chosen by a hash), which keeps the main question in the majority. The answer comes from the
  construction, like the main label.
- `--polarity`: which variants of the main question to use. The default is `direct`; `reversed` gives the
  robustness layer, `all` mixes both.
- `--exclude-kinds`: leave contrast kinds out, to hold a kind back for dev and test.

    uv run torenia records --rows train.jsonl \
        --instructions instr-train/instructions.jsonl --polarity all --output train.records.jsonl

options:
  -h, --help            show this help message and exit
  --rows ROWS [ROWS ...]
                        accepted rows (torenia.synth.accept)
  --output OUTPUT
  --instructions INSTRUCTIONS
                        instruction variants (torenia.synth.instructions)
  --requirements {all,one}
                        add questions about single requirements
  --polarity {direct,reversed,all}
  --exclude-kinds EXCLUDE_KINDS
                        regular expression; rows whose contrast kind matches are left out
```

## `torenia train`

Train the decision model.

```text
usage: torenia train [-h] --train TRAIN --validation VALIDATION --output OUTPUT [--seed SEED]
                     [--fraction FRACTION] [--max-steps MAX_STEPS] [--batch-size BATCH_SIZE]
                     [--gradient-accumulation GRADIENT_ACCUMULATION]
                     [--learning-rate LEARNING_RATE] [--rank RANK] [--alpha ALPHA]
                     [--lora-dropout LORA_DROPOUT] [--head-learning-rate HEAD_LEARNING_RATE]
                     [--max-length MAX_LENGTH] [--pool-weight POOL_WEIGHT] [--brier BRIER]
                     [--group-batches] [--pair-weight PAIR_WEIGHT] [--pair-margin PAIR_MARGIN]
                     [--shuffle-evidence SHUFFLE_EVIDENCE] [--average-from [AVERAGE_FROM ...]]
                     [--predict [PREDICT ...]] [--predict-at [PREDICT_AT ...]] [--export]
                     [--model MODEL] [--revision REVISION] [--device DEVICE]

Train the decision model: a LoRA on the Qwen3.5 language model, and a head over the candidate codes.

With the default options this is the base recipe: one order of batches, one loss, optimizer and schedule,
and one export. Options that are off by default change one thing each:

- `--group-batches`: the two records of a batch come from the same group, a sufficient state with an
  insufficient one where the group has both. A group is one constructed setting with its contrasts, so
  the two records differ in little else than what decides the label.
- `--pair-weight W --pair-margin M` (with `--group-batches`): adds W times a hinge on the gap between
  the two records' logits, softplus(M - (z_sufficient - z_insufficient)), for batches that hold both.
- `--shuffle-evidence P`: with probability P a record is trained with its evidence in another order
  (the numbers are rewritten to the new positions). A search returns evidence in an order of its own.
- `--average-from F...`: from the fraction F of the steps on, the weight change (LoRA product and head)
  is averaged over the steps. Each average is scored and exported next to the last step's weights, so
  one run compares the two.
- `--brier W`: adds W times a Brier term to the loss (torenia.training.losses).

`--predict FILE...` scores record files at the end with the model in memory, for the last step and for
the average, without writing an export. `--export` writes a text-only export (torenia.decision loads it).

    uv run --no-sync torenia train --train train.records.jsonl --validation dev.records.jsonl \
        --output runs/main-s42 --seed 42 --predict dev.records.jsonl --export

Needs one GPU, and the `train` dependency group. The loop, the model wrapper, the batching, the
schedule and the export are adapted from saihai's `saihai/training.py` and `saihai/training_model.py`
(https://github.com/hotchpotch/saihai, Apache-2.0, commit 4c84b1ab2f4017341183f09c579cf30955498b01).
torenia does not import saihai.

options:
  -h, --help            show this help message and exit
  --train TRAIN         torenia.records output
  --validation VALIDATION
                        torenia.records output of a separate split
  --output OUTPUT
  --seed SEED
  --fraction FRACTION   share of the training settings to use
  --max-steps MAX_STEPS
  --batch-size BATCH_SIZE
                        training rows per microbatch
  --gradient-accumulation GRADIENT_ACCUMULATION
                        microbatches per optimizer step
  --learning-rate LEARNING_RATE
                        LoRA learning rate
  --rank RANK           LoRA rank
  --alpha ALPHA         LoRA scaling numerator
  --lora-dropout LORA_DROPOUT
                        LoRA dropout probability
  --head-learning-rate HEAD_LEARNING_RATE
                        candidate head learning rate (0 freezes the head)
  --max-length MAX_LENGTH
                        input token limit
  --pool-weight POOL_WEIGHT
                        multiply CE and Brier on training rows with metadata.pool (default: 1)
  --brier BRIER
  --group-batches
  --pair-weight PAIR_WEIGHT
  --pair-margin PAIR_MARGIN
  --shuffle-evidence SHUFFLE_EVIDENCE
                        probability per record
  --average-from [AVERAGE_FROM ...]
                        fractions of the steps from which to average
  --predict [PREDICT ...]
                        record files to score at the end
  --predict-at [PREDICT_AT ...]
                        fractions of the steps at which the --predict files are also scored (0:
                        before the first step)
  --export              write the text-only export(s)
  --model MODEL         base model: a Hub ID or a local directory (default: the pinned Qwen3.5-4B)
  --revision REVISION   the commit of --model on the Hub; needed for a Hub ID
  --device DEVICE
```

## `torenia average`

Average the weights of several exports.

```text
usage: torenia average [-h] --exports EXPORTS [EXPORTS ...] --output OUTPUT

Merge the weights of several trained exports into one model (a uniform average, a "model soup").

Runs of the same recipe that differ only in the seed learn different weight changes, and their false
stops and missed stops differ from seed to seed. Averaging their weights gives one model of the same
shape, which is served like any single run: one GGUF, one forward pass.

The exports are merged models (base weights plus the LoRA change), so averaging them averages the
changes themselves. Averaging the LoRA factors A and B separately would not: the change is their product.

    uv run torenia average \
        --exports RUN-s42/export RUN-s7/export RUN-s1/export RUN-s2/export --output SOUP

Needs torch and safetensors. The output is an export like its sources: every file
but `model.safetensors` is copied from the first export, after checking that all exports hold the same
bytes, and `merge.json` records the method, the sources and the hashes. Memory: one float32 copy of the
model (4 bytes per parameter) plus one export at a time.

options:
  -h, --help            show this help message and exit
  --exports EXPORTS [EXPORTS ...]
                        export directories
  --output OUTPUT
```

## `torenia serve`

Verify a released GGUF for its task and start llama-server.

```text
usage: torenia serve [-h] [--check-only] {stop,general} model

Start a local llama-server with a released GGUF for an explicit task.

positional arguments:
  {stop,general}  stop for sufficiency, general for ranking, selection and review
  model           path to the released GGUF

options:
  -h, --help      show this help message and exit
  --check-only    verify the file without starting llama-server
```

## `torenia predict`

Score records with an export or a llama-server.

```text
usage: torenia predict [-h] --records RECORDS (--export EXPORT | --server SERVER)
                       [--expect-role {stop,general}] [--device DEVICE] --output OUTPUT

Score records with a trained model: the Transformers export, or a GGUF behind llama-server.

Writes the ID and p for noul, or the ordered probabilities for choice and score.

    uv run torenia predict --records dev.records.jsonl --export RUN/export --output dev.pred.jsonl
    uv run torenia predict --records dev.records.jsonl --server http://127.0.0.1:8099 \
        --output dev.pred.jsonl

`--export` needs torch, transformers and tokenizers (torenia.decision); `--server` needs nothing installed.

options:
  -h, --help            show this help message and exit
  --records RECORDS     torenia.records output
  --export EXPORT       export directory, loaded with Transformers
  --server SERVER       llama-server base URL
  --expect-role {stop,general}
                        check the torenia serve alias before scoring
  --device DEVICE       where --export is loaded
  --output OUTPUT
```

## `torenia research`

Run or replay a web search loop with a decision model.

```text
usage: torenia research [-h] --questions QUESTIONS --directory DIRECTORY --run RUN
                        [--policy {torenia,reader,reference}] [--rounds {1,2,3,4,5,6}]
                        [--threshold THRESHOLD] [--coverage {retain,focus,uncertain}]
                        [--from-run FROM_RUN] [--answer-at ANSWER_AT] [--server SERVER]
                        [--gguf GGUF] [--live] [--budget-usd BUDGET_USD]
                        [--pair-percent PAIR_PERCENT] [--limit LIMIT] [--references REFERENCES]

Compare search decisions on public questions with a live web API or replay their saved calls.

Use a separate run name for each policy. All runs in a directory share the same questions,
search cache and cost ledger. Offline replay is the default. Live calls use OPENAI_API_KEY.
Only submit public questions. Keep the directory private.

options:
  -h, --help            show this help message and exit
  --questions QUESTIONS
                        public JSONL with id and question
  --directory DIRECTORY
                        private journal and output directory
  --run RUN             arm name, e.g. baseline or candidate
  --policy {torenia,reader,reference}
  --rounds {1,2,3,4,5,6}
  --threshold THRESHOLD
                        raw stop logit fixed on development data
  --coverage {retain,focus,uncertain}
                        reserve evidence per independent requirement, optionally seek missing
                        facts
  --from-run FROM_RUN   replay a recorded torenia run for --answer-at
  --answer-at ANSWER_AT
                        answer using only the evidence kept at this one-based round
  --server SERVER
  --gguf GGUF           GGUF loaded by the local server, checked in live mode
  --live                allow paid calls and local inference on cache misses
  --budget-usd BUDGET_USD
                        maximum estimated API cost for this directory, including previous calls
  --pair-percent PAIR_PERCENT
                        save a stable 1–100 percent sample of initial states for offline paired
                        evaluation
  --limit LIMIT         run the first N questions, e.g. for a pilot
  --references REFERENCES
                        grade against a separate JSONL of id, answer entries
```

## `torenia research report`

Report search outcomes by domain and question type.

```text
usage: torenia research report [-h] --questions QUESTIONS --directory DIRECTORY --runs RUNS
                               [RUNS ...] [--baseline BASELINE] [--by-round]
                               [--blind BLIND | --reviewed REVIEWED]

Summarize completed research arms on the same questions. Never read a partial arm as complete.

options:
  -h, --help            show this help message and exit
  --questions QUESTIONS
  --directory DIRECTORY
  --runs RUNS [RUNS ...]
                        completed arm names
  --baseline BASELINE   compare each other graded run to this member of --runs
  --by-round            show evidence and sufficiency for matched search paths
  --blind BLIND         write a new private JSONL of distinct answers to review
  --reviewed REVIEWED   score with a completed blind review, preserving API grades
```

## `torenia audit rankings`

Compare review policies on saved rankings and judgments.

```text
usage: torenia audit rankings [-h] --input INPUT [--output OUTPUT] [--details]

Compare three review policies offline on one batch of judged rankings.

options:
  -h, --help       show this help message and exit
  --input INPUT    one JSON batch of rankings and judgments
  --output OUTPUT  new JSON report (default: stdout)
  --details        include question IDs and changed or missing passage IDs
```

## `torenia score`

Metrics of the stop decision.

```text
usage: torenia score [-h] --records RECORDS --predictions PREDICTIONS [--threshold THRESHOLD]
                     [--output OUTPUT]

Metrics for the stop decision, from records and predictions (torenia.evaluation.predict).

The report gives:
- group accuracy: a contrast group counts only when every state in it is decided correctly. Item
  accuracy hides differences that this shows, because most states of a group are easy.
- false stops: stops on states that are not sufficient, with a one-sided 95% exact upper bound on the
  rate among stops.
- the same by form, contrast kind and domain, and NLL, Brier and ECE of the probability.
  ECE here bins the stop probability into 15 equal-width bins and compares it with the share of states
  that should stop. SearchJev's code bins the confidence of the chosen option instead (also 15 bins), so
  the two numbers are not the same quantity.

A record with reversed polarity is turned back first, so every number is about "stop".

    uv run torenia score --records dev.records.jsonl --predictions dev.pred.jsonl --threshold 0.5

options:
  -h, --help            show this help message and exit
  --records RECORDS
  --predictions PREDICTIONS
  --threshold THRESHOLD
  --output OUTPUT
```

## `torenia calibrate`

Fit the temperature and choose the threshold.

```text
usage: torenia calibrate [-h] --records RECORDS --predictions PREDICTIONS
                         [--max-false-stops MAX_FALSE_STOPS] [--false-stop-limit FALSE_STOP_LIMIT]
                         [--stop-share STOP_SHARE] [--output OUTPUT] [--soften-negative]

Fit the temperature and choose the stop threshold on human-labelled states.

Input: records of labelled states from real searches, in the format of `torenia records` (such states are
labelled outside this repository), and the probabilities that the distributed, quantized GGUF returned for
them with temperature 1 (`torenia predict --server`).

1. Temperature: the single T that minimizes the negative log-likelihood of the human labels, applied to
   the logit, searched between 0.05 and 20 (`temperature_at_bound` is true when it stops at an end).
   `torenia export gguf` writes temperature 1; to apply T, divide the logit by it on the caller's side or
   write it into the GGUF's `qwen35.decision.temperature.noul` yourself.
2. Threshold, on the calibrated probability, by two rules. An ambiguous state counts as not sufficient.

   - `chosen`: the lowest threshold with at most `--max-false-stops` stops on states a person did not
     judge sufficient. With few such states among the calibration states, this rule rests on very few
     examples.
   - `chosen_by_share`: the threshold at which `--stop-share` of the sufficient states stop (0.6 unless
     given). It does not depend on how many false stops the calibration states happen to hold. It is also
     given at temperature 1 (`threshold_at_temperature_1`), for a GGUF that keeps the temperature of the
     export; both thresholds stop the same states.

   The table also gives the missed stops at each threshold: sufficient states that would not stop.

3. Size of the acceptance test: how many stops, and so how many questions, a claim about the false-stop
   rate needs, given the share of states a person judged sufficient. This uses the labels only.

4. By search source (when the records carry `metadata.search`): the metrics of each source at the pooled
   temperature, and a leave-one-source-out check. The temperature is fitted on the other sources and
   applied to the left-out one. That is the situation of a search the model has never been calibrated
   on, such as a company's own search.

The states of one question are not independent. Counts are reported per state and per question, and the
upper bound on the false-stop rate uses the stops as given: read it as optimistic when a question
contributes several states.

    uv run torenia calibrate --records real.records.jsonl --predictions real.pred.jsonl

options:
  -h, --help            show this help message and exit
  --records RECORDS
  --predictions PREDICTIONS
                        probabilities at temperature 1
  --max-false-stops MAX_FALSE_STOPS
  --false-stop-limit FALSE_STOP_LIMIT
                        the bound the acceptance test has to show
  --stop-share STOP_SHARE
                        the share of the sufficient states that stop
  --output OUTPUT
  --soften-negative     also fit a second temperature below 0.5 for diagnosis
```

## `torenia compare`

Compare two models on the same states (AUC, bootstrap).

```text
usage: torenia compare [-h] --records RECORDS --predictions PREDICTIONS --baseline BASELINE
                       [--resamples RESAMPLES] [--seed SEED]

Compare two models on the same labelled states by how well they rank them (AUC).

Use it to ask whether one model, such as the trained one, is clearly better than another, such as the
untrained base, on labelled states from real searches. A threshold would have to be chosen for each model, so the comparison uses the area under the
ROC curve, which needs none: the probability that a sufficient state gets a higher score than a state
that is not sufficient, with ties counted as half.

The difference is tested with a paired bootstrap over questions (the states of one question are drawn
together). "Clearly better" means that the one-sided 95% lower bound of the difference is above zero.

    uv run torenia compare --records real.records.jsonl \
        --predictions real.model.pred.jsonl --baseline real.base.pred.jsonl

options:
  -h, --help            show this help message and exit
  --records RECORDS
  --predictions PREDICTIONS
                        the model's probabilities
  --baseline BASELINE   the baseline's probabilities
  --resamples RESAMPLES
  --seed SEED
```

## `torenia screen`

Compare training runs on a fixed yardstick.

```text
usage: torenia screen [-h] --records RECORDS [--order ORDER] [--extra [EXTRA ...]] --runs RUNS
                      [RUNS ...] [--output OUTPUT]

Compare training runs on the yardstick fixed before they were run.

For every run directory and every set of weights it scored (`last`, `average50`, ...):

- false stops, missed stops and group accuracy on the development records (torenia.evaluation.score);
- the margin inside each group: the lowest logit gap z of its sufficient states minus the highest z of
  its other states. Counts of wrong decisions barely move once a model is good; the margin still does.
- with `--order`: how many reordered records are decided differently from the record they came from,
  and how far z moves;
- with `--extra`: false stops and missed stops on further record files (for example a held-out domain).

Runs named `<recipe>-s<seed>` are also summarized per recipe: the mean and the worst seed.

    uv run torenia screen --records dev.main.jsonl --order dev.order.jsonl \
        --extra heldout.main.jsonl --runs runs/base-s42 runs/base-s7 runs/group-s42 runs/group-s7 --output screen.json

options:
  -h, --help            show this help message and exit
  --records RECORDS     the development records the runs scored
  --order ORDER         torenia.evaluation.stress order output of the same records
  --extra [EXTRA ...]   further record files the runs scored
  --runs RUNS [RUNS ...]
                        run directories of torenia.training.train
  --output OUTPUT
```

## `torenia stress`

Make stress records (evidence in another order).

```text
usage: torenia stress [-h] {order} ...

Records that test robustness: the same states with something changed that should not matter.

    uv run torenia stress order --records dev.records.jsonl --output dev.order.jsonl

`order` writes every record that has at least two pieces of evidence again with the evidence in another
order (the numbers are rewritten to the new positions). The label stays: a state is built from a set of
snippets and shown in a random order. The new record's ID is the old one plus `:order1`, `:order2`, and
`metadata.stress_of` names the record it came from.

positional arguments:
  {order}

options:
  -h, --help  show this help message and exit
```

## `torenia export gguf`

Convert an export to GGUF with the decision metadata.

```text
usage: torenia export gguf [-h] --export EXPORT --llama-cpp LLAMA_CPP
                           [--quantize-binary QUANTIZE_BINARY] --output-dir OUTPUT_DIR
                           [--name NAME]
                           [--quantizations [{Q8_0,Q6_K,Q5_K_M,Q5_K_S,Q4_K_M,Q4_K_S,Q3_K_L,Q3_K_M,Q3_K_S,Q2_K,Q5_0,Q4_0,IQ4_XS,IQ4_NL} ...]]
                           [--threads THREADS] [--keep-raw]

Turn an export into the GGUF files llama.cpp serves at `/v1/systemone`.

1. Convert the export to a BF16 GGUF with llama.cpp's own `convert_hf_to_gguf.py`.
2. Add what the decision endpoint reads: the type `pplx-decider`, the longest input, the number of
   candidate codes, a temperature of 1 for every question type, and the template that renders the
   prompt as it was in training (`templates/systemone_pplx.jinja` with the contract's prefix and
   suffix). The tensors are copied unchanged, and every tensor's hash is checked after the copy.
3. Quantize with llama.cpp's `llama-quantize`, and check that the added metadata and the tokenizer
   survived.

`gguf-export.json` records the hashes of the export, the converter, the quantizer and every GGUF.

    uv run torenia export gguf --export RUN/export --llama-cpp /path/to/llama.cpp \
        --output-dir RUN/gguf --name torenia-4b --quantizations Q8_0 Q6_K

Needs a llama.cpp checkout with `llama-quantize` built (developed against the commit named in NOTICE.md),
and the Python packages its converter needs. Adapted from saihai's `saihai/gguf.py`, `saihai/convert_gguf.py` and
`scripts/export_gguf.py` (https://github.com/hotchpotch/saihai, Apache-2.0, commit
4c84b1ab2f4017341183f09c579cf30955498b01), which made the same files; the template is saihai's,
unchanged. torenia does not import saihai.

options:
  -h, --help            show this help message and exit
  --export EXPORT       export directory (torenia.decision)
  --llama-cpp LLAMA_CPP
                        llama.cpp checkout (see NOTICE.md for the commit)
  --quantize-binary QUANTIZE_BINARY
                        default: build/bin/llama-quantize of the checkout
  --output-dir OUTPUT_DIR
  --name NAME           file name stem of the GGUFs
  --quantizations [{Q8_0,Q6_K,Q5_K_M,Q5_K_S,Q4_K_M,Q4_K_S,Q3_K_L,Q3_K_M,Q3_K_S,Q2_K,Q5_0,Q4_0,IQ4_XS,IQ4_NL} ...]
  --threads THREADS
  --keep-raw            keep the GGUF from before the metadata was added
```

## `torenia check gguf`

Check a served GGUF against the Transformers export.

```text
usage: torenia check gguf [-h] --export EXPORT --server SERVER --rows ROWS --renderer RENDERER
                          --template TEMPLATE [--limit LIMIT] [--device DEVICE] --output OUTPUT

Parity check: a GGUF served by llama.cpp's /v1/systemone against the Transformers export.

For every row this checks, in order:
1. text: the prompt of the training record (torenia.decision), the same code's prompt for the
   /v1/systemone request, and the prompt llama.cpp's own template engine renders
   (native/render_systemone) are byte-identical;
2. tokens: llama-server's tokenization of that prompt equals the training tokenizer's token IDs,
   and the server reports the same number of input tokens for the request;
3. probabilities: the server's noul probability against the Transformers export's.

Needs torch, transformers and tokenizers, with llama-server already serving the GGUF:

    uv run torenia check gguf --export RUN/export \
        --server http://127.0.0.1:8099 --rows dev.jsonl --renderer render_systemone \
        --template systemone.jinja --limit 200 --output parity.json

options:
  -h, --help           show this help message and exit
  --export EXPORT
  --server SERVER
  --rows ROWS          accepted torenia rows
  --renderer RENDERER
  --template TEMPLATE  the GGUF's tokenizer.chat_template.systemone
  --limit LIMIT
  --device DEVICE      where --export is loaded (cuda, cpu, mps)
  --output OUTPUT
```
