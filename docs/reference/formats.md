# Files and records

Every file the commands write is JSON Lines (one object per line) or a JSON report. `torenia records` writes
a manifest next to its output (`records.jsonl` gets `records.manifest.json`: the protocol, the SHA-256 of the
inputs and the output, and counts). `synth instructions`, `synth evidence` and `synth verify` keep a
`manifest.json` in their output directory, with the options of the run. No command overwrites a file, except `synth vocabulary`, which
writes the sheet and the approval it is asked to write.

## Review budgets (`torenia audit rankings`)

One JSON object holds a batch of rankings and binary judgments. The
[ranking audit guide](../guides/ranking-audit.md#bring-your-own-rankings) gives a complete input.
The output schema is `torenia.review-audit.v1`. Check `status` before reading `policies`.
An incomplete batch lists the number of missing judgments and sets `policies` to `null`.
The [report fields](../guides/ranking-audit.md#read-the-report) distinguish losses of individual
passages from questions that lose their last hit.

## Rows (`torenia synth accept`, `torenia synth shape`)

One accepted state of a setting, schema `torenia-row-v1`:

| Field | What it holds |
| --- | --- |
| `schema` | `torenia-row-v1` |
| `id` | `<setting>:<kind>`: the setting and the contrast this state shows |
| `group` | the contrast group: the setting, or the setting a twin was made from. States of one group differ in one contrast and are never split across train and test |
| `domain`, `question_kind` | the setting's domain (`施設`, `交通`, ...) and question type (`single`, `multi`, `compare`, `bridge`) |
| `kind` | the contrast: `clean`, `with_decoys`, `missing_r1_to_entity`, `conflict`, `conflict_corrected`, `doc_without_r1`, ... |
| `label`, `target` | `sufficient`, `insufficient` or `ambiguous` (conflicting evidence); `target` is 1.0 for `sufficient` and 0.0 otherwise |
| `question` | the question, as the generator wrote it |
| `evidence` | the snippets in the order shown: `id`, `site`, `title`, `text`, and the `facts` each carries. After `synth shape`, also `site_name` and `shape` (what was changed on the surface). A long article has `parts`, its paragraphs |
| `requirements` | what the question asks for, one entry per requirement (`r1`, `r2`, ...) |
| `supported` | for each requirement, whether the pieces shown answer it (`true`), with no open conflict |
| `roles` | the role of each piece shown: `support`, `near_miss`, `conflict`, `correction`, `irrelevant`, `variant`, or `filler` for a paragraph without a fact |
| `split`, `form` | the split the row was accepted for, and `snippets` or `document` |
| `provenance` | the setting's seed, the generator (model, revision, seed), the label rule, the verifiers' verdicts, and why the row was kept or set aside |

Rows set aside by the verifiers (see [design](../design.md)) are written apart (`rows.boundary.jsonl`) and are
not used for training.

## Records (`torenia records`)

What the model is trained on and scored with. The input is the one llama-server's `/v1/systemone` receives:

```json
{
  "id": "…:clean",
  "parent_id": "…",
  "group_id": "…",
  "subset": "torenia/施設",
  "input": {
    "state": {"question": "…", "evidence": [{"number": 1, "source": "…", "title": "…", "text": "…"}]},
    "instructions": "…",
    "type": "noul",
    "options": [{"label": "false", "description": "…"}, {"label": "true", "description": "…"}]
  },
  "target": {"probabilities": [0.0, 1.0]},
  "metadata": {"protocol": "torenia-saihai-noul-v2", "label": "sufficient", "kind": "clean", "polarity": "direct", "…": "…"}
}
```

- The ID of the main question is the row's ID; a question about one requirement adds `#r1`, `#r2`, ...
- `number` is the position of a snippet, from 1, never an internal ID.
- `target` gives the probabilities of `false` and `true`. A `reversed` wording asks the opposite question
  (must the search go on?), and its target is flipped; `metadata.polarity` says which.
- `metadata` also keeps `question_kind`, `split`, `form`, the wording's `variant`, and `question`
  (`sufficient`, or `requirement` for a question about one requirement). `torenia score` reports by these.
- Records of real searches, for `torenia calibrate` and `torenia compare`, take the same form; a
  `metadata.search` field names the search source.

## Instruction wordings (`torenia synth instructions`)

One wording per line: `id`, `question` (`sufficient` or `requirement`), `polarity` (`direct` or `reversed`),
`instructions`, and `criteria` with the texts of `false` and `true`. A requirement wording has the placeholder
`{requirement}`. `torenia records --instructions` picks one wording per record by a hash of its ID.

## Predictions (`torenia predict`)

One line per record: `{"id": "...", "p": 0.93}`, the probability of `true` at temperature 1. `torenia score`,
`calibrate` and `compare` read these with the records.

## The export (`torenia train`, `torenia average`)

A directory loadable with Transformers (`config.json`, `model.safetensors`, `tokenizer.json`), plus the
contract `decision_inference.json` (`decision-inference.json` in exports made before 2026-12-16, which are still
read), which fixes what training fixed:

| Key | What it fixes |
| --- | --- |
| `prompt_version` | `saihai-pplx-json-v1`, the prompt format |
| `prompt_prefix`, `prompt_suffix` | the text around the JSON of the input |
| `codes`, `code_token_ids` | the option codes (`A`, `B`, ...) and their token IDs: the output-head rows read for the probabilities |
| `max_input_tokens` | the longest input; a longer one is refused, never cut |
| `temperature` | 1 from training; `torenia calibrate` fits another |
| `tokenizer_file`, `vocab_size` | the tokenizer and the size of the vocabulary |
| `base` | the base model's Hub ID and revision. Exports made before 2026-12-16 also carry `model_id`, `<base Hub ID>-saihai`, a name saihai's exports carry; it names no published model, nothing reads it, and it is no longer written |
| `training_max_input_tokens`, `serialization`, `max_score_levels` | the same limit as seen in training, how numbers in the input JSON are written (6 significant digits), and the most levels a score question may have |

## The GGUF (`torenia export gguf`)

The GGUF keeps the contract in metadata that llama.cpp's decision endpoint reads, under the architecture's
prefix (`qwen35.` for Qwen3.5):

| Key | Value |
| --- | --- |
| `<arch>.decision.type` | `pplx-decider` |
| `<arch>.decision.max_input_tokens` | the contract's limit |
| `<arch>.decision.compatibility.max_candidates` | the number of codes |
| `<arch>.decision.temperature.noul` (and `.choice`, `.score`) | the contract's temperature |
| `tokenizer.chat_template.systemone` | the prompt template, with the contract's prefix and suffix |

`torenia check gguf` reads accepted rows and asks each of them, with the fixed wording of `torenia.records`,
both of a llama-server running the file and of the Transformers export. It compares, row by row, the prompt
text, the tokens and the probabilities.
