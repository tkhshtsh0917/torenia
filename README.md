# ![torenia](assets/wordmark.svg)

torenia helps reviewers find evidence in Japanese search results. Rank passages, select up to two
passages for two explicit requirements, or prioritize claims for checking against a cited source.

**New in v0.8.1** · [Check which model you are running](docs/guides/serve.md#start-it)
The stop and general models share a filename. `torenia serve` checks the GGUF against
the release digests before launch. Use `--check-server` in the examples to catch a
connection to the wrong service before sending evidence.

[Would another search help?](docs/guides/research.md#collect-paired-answers-offline-experimental)
Record a sample of first searches, including cases where torenia stopped. Compare answers
before and after a local follow-up and review the citations without seeing the stop decision.
This experimental evaluation tool is opt-in. The models and default search behavior are unchanged.

[Compare two rankings](docs/guides/ranking-diff.md) for the same
question and passages. Did the new top five lose the last relevant result?
The Python helper tells you which passages to judge next and when you can stop.
Try it offline from this checkout with Python 3.11 or later. No model, API key or server is needed.

```bash
uv run --locked python examples/compare_rankings.py
```

In the example, two judgments establish that the top two lost one relevant passage.
A third tells you whether any relevant passage remains. You can also correct or
withdraw a judgment and recompute the comparison.

In [two replays of Japanese rankings](docs/guides/ranking-diff.md#evaluation),
comparing the top five required 288 of 2,190 judgments on NoMIRACL and 3,819 of
5,967 on ESCI. Savings depend on how much the top results overlap. The comparison
measures changes in membership and cannot tell you which order is better within the top five.

Already have judgments for every passage? [Audit a review budget](docs/guides/ranking-audit.md)
to compare three ways to allocate the same number of reviews across questions.

**Hugging Face migration · 27 December 2026.** Both repositories in the
[Hugging Face collection](https://huggingface.co/collections/tkhshtsh0917/torenia-japanese-retrieval-decisions)
now serve v0.3.0 on `main`. For search stopping, pin `--revision v0.1.0` or the original commit before downloading.
[Update downloads from the two older relevance repositories](docs/guides/relevance.md#move-from-v020)
before 26 January 2027 at 09:00 UTC. Existing v0.2.0 weights still work.

**Select the revision explicitly.** The original stop model uses the same repository names and Q8_0 filename.
Keep the files in separate directories. From this checkout, [`torenia serve`](docs/guides/serve.md#start-it)
checks the file against the release digests for your chosen task before starting llama-server.
The examples use `--check-server` to catch a mix-up between the two running services.

| Use case | Transformers | GGUF | Guide |
| --- | --- | --- | --- |
| Rank, select and review · v0.3.0 weights | [torenia-4B](https://huggingface.co/tkhshtsh0917/torenia-4B/tree/v0.3.0) | [Q8_0 recommended](https://huggingface.co/tkhshtsh0917/torenia-4B-GGUF/tree/v0.3.0) | [Ranking](docs/guides/relevance.md) · [Selection](docs/guides/selection.md) · [Claim review](docs/guides/review.md) |
| Decide whether to stop searching · v0.1.0 | [torenia-4B](https://huggingface.co/tkhshtsh0917/torenia-4B/tree/19092b78bdeb9eefab055e9299c4afcca84ee799) | [Stop model GGUF](https://huggingface.co/tkhshtsh0917/torenia-4B-GGUF/tree/d4cd8e66e0bec4270e2517388f24dc14d1a7a435) | [Serve the stop model](docs/guides/serve.md) |

## Recover missing passages from saved HTML

The [HTML recovery preview introduced in v0.5.0](docs/guides/html-recovery.md) retries pages that yield no passages
and fills unused candidate slots. Existing extraction and selection calls keep their defaults.
Try it locally on two fictional library pages without a model or a server.

```bash
uv run --locked python examples/recover_passages.py
```

The example keeps the first library’s opening year and recovers the second from a page-wide form.
In a [replay of 44 Japanese development questions](docs/guides/html-recovery.md#evaluation),
AI reviewers judged whether the displayed passages covered both requirements. With one search
per requirement, recovery raised coverage from 20 to 21 questions on the original HTML and
from 23 to 25 on an expanded collection. The same question improved on both collections.
With 55 searches, the number of fully covered questions stayed the same on each collection.
The helper only processes HTML you supply.

## Rank Japanese passages with v0.3.0

Score each retrieved passage against one question. A passage that answers one part of the question can rank first
even when the other parts still need evidence. Use the ordering to prioritize human review. Check low ranks too,
and keep the final labeling decision with a reviewer.

From this checkout, use the Hugging Face CLI and a llama.cpp build with `/v1/systemone` (tested with build 13368).

```bash
hf download tkhshtsh0917/torenia-4B-GGUF torenia-4b-Q8_0.gguf --revision v0.3.0 --local-dir ./torenia-030 &&
uv run --locked torenia serve general ./torenia-030/torenia-4b-Q8_0.gguf
```

Run the example in another terminal from the same checkout.

```bash
uv run --locked python examples/rank_passages.py --server http://127.0.0.1:8100 --check-server
```

The passage with an opening year (`year`) should rank above a passage about a weekly closing day (`hours`).
The [relevance guide](docs/guides/relevance.md) includes the Transformers command, a JSON example and the
2,048-token input limit. Keep stop thresholds and prompts separate from ranking scores.

On 738 questions with both positive and negative judgments from Japanese MIRACL dev, Q8_0 ranked 7,663 judged
passages with **0.8324 MAP**. The same decision interface on the base model scored 0.7674. Reviewing the top half
per question would miss 175 of 1,594 positive passages. These results concern reranking a judged pool.
See the [evaluation and limits](docs/guides/relevance.md#evidence-for-this-use) before applying them elsewhere.

## Select passages for two requirements

If a question asks when two libraries opened, the first two results might both describe the same
library. Give each library its own question and score the same candidates against both.

```bash
uv run --locked python examples/select_passages.py --server http://127.0.0.1:8100 --check-server
```

In this example, `leaders` and `selected` are both `["blue", "white"]`. The result also includes both
scores for every distinct passage. A passage can lead a column even when the answer is missing.

In a [separate v0.4.0 check on 88 questions](docs/guides/selection.md#evaluation), AI reviewers found support
for both requirements in **37 of 88** selections, compared with **25 of 88** for the first two candidates
from the same pools. Scoring the whole question gave 36, as did using the base model per requirement.
These counts measure evidence in the displayed passages. Final answer quality was outside the study.

## Review claims with the same server

```bash
uv run --locked python examples/review_evidence.py --server http://127.0.0.1:8100 --check-server
```

Read `passages` from most to least relevant. Read `review_first` from weakest to strongest support.
In the fictional example, the source gives 1995 for a library whose claimed opening year is 1992.
Check that claim first. The [preview guide](docs/guides/review.md) covers input, evaluation and limitations.
Keep every claim in the queue. A high score can still hide a contradiction.
For a longer answer, [split it into claims](docs/guides/review.md#split-an-answer-without-losing-conditions)
and track unanswered parts of the question separately.

## Check evidence sufficiency with v0.1.0

Use the [v0.1.0 stop model](https://huggingface.co/tkhshtsh0917/torenia-4B-GGUF/tree/d4cd8e66e0bec4270e2517388f24dc14d1a7a435) to decide whether the
evidence covers the entire question. Follow the [serving guide](docs/guides/serve.md) for the server build
and the request format. Keep its 8,192-token context and threshold separate from the relevance service.

```bash
hf download tkhshtsh0917/torenia-4B-GGUF torenia-4b-Q8_0.gguf --revision d4cd8e66e0bec4270e2517388f24dc14d1a7a435 --local-dir ./stop-010 &&
uv run --locked torenia serve stop ./stop-010/torenia-4b-Q8_0.gguf
```

In another terminal, try `uv run --locked python examples/ask_llama_server.py --check-server --threshold 0.0407` with this Q8_0 file.

Stop when the returned probability reaches the threshold of the model card, and check that threshold on your own search ([docs/guides/calibrate.md](docs/guides/calibrate.md)). The default recipe targets this task. Each model card describes its own training mix. The checkout does not include the full training sets or reproduce either release end to end.

## Design

The following design describes the published v0.1.0 stop model.

- **Task:** evidence sufficiency as a yes/no (`noul`) decision, made after a search has started: stop and answer, or keep searching. Whether to search at all is left to the agent or RAG pipeline.
- **Model:** Qwen3.5-4B with a LoRA adapter and a head over option codes, trained with this repository's training loop (adapted from [saihai](https://github.com/hotchpotch/saihai); saihai is not a dependency).
- **Serving:** a GGUF file for [llama.cpp](https://github.com/ggml-org/llama.cpp)'s native `/v1/systemone` endpoint. The prompt template and a temperature are stored in the file's metadata. `torenia export gguf` writes the temperature of the export, which is 1 from training; the [model card](https://huggingface.co/tkhshtsh0917/torenia-4B/tree/19092b78bdeb9eefab055e9299c4afcca84ee799) gives the recommended stop threshold and how it was set, and `torenia calibrate` fits a temperature and a threshold on your own labelled states.
- **Data:** every training row is synthetic. A program draws a fictional setting (entities, facts, values), and self-hosted open-weight models write the question and the evidence from it. The fixed words of a setting, such as entity types and attribute names, come from tables that a coding agent drafted and the maintainer read and approved in full ([docs/vocabulary.md](docs/vocabulary.md), `torenia synth vocabulary`). Labels come from how each row was constructed, and two other models point at defects. No question, evidence text, instruction or label is written by a hosted model API.
- **Evaluation:** `torenia score` reports the stop decision on a held-out synthetic split, with an exact one-sided upper bound on the false-stop rate. `torenia calibrate` and `torenia compare` read labelled states from real searches in the same record format; those states and their labels are made outside this repository.

Task design and calibration ideas follow [SearchJev](https://arxiv.org/abs/2610.05107). torenia does not use SearchJev's weights or data.

## The command

Run `torenia --help` for the data, training and evaluation commands. The selection helper is a Python API.

| Step | Commands |
| --- | --- |
| Synthetic data | `torenia synth settings`, `twins`, `evidence`, `states`, `verify`, `accept`, `shape`, `instructions`, `vocabulary` |
| Checks of the data | `torenia check overlap`, `torenia check shortcuts` |
| Records and training | `torenia records`, `torenia train`, `torenia average` |
| Serving | `torenia serve` |
| Evaluation | `torenia predict`, `score`, `calibrate`, `compare`, `screen`, `stress` |
| Export | `torenia export gguf`, `torenia check gguf` |

`scripts/synthesize_split.sh` runs one split of synthetic data from the settings to shaped rows. The guides in
[docs/](docs/index.md) walk through serving, calibration, the data, training and the export, and
[examples/](examples/README.md) has short scripts that ask the model and put it into a search loop.

No command overwrites a file: an output that exists is refused before any work is done. `synth evidence` and `synth verify` are the exception by design; they continue a run directory whose manifest matches. `synth vocabulary` writes the sheet and the approval it is asked to write.

## Setup

The repository is a snapshot of research code, used from a checkout; it is not published on PyPI. The code runs in three environments:

| Work | Where | Environment |
| --- | --- | --- |
| Settings, states, acceptance, records, scoring, calibration, tests | Any machine, CPU | This repository's uv project (`uv.lock`); `check shortcuts` needs the `checks` group, which `dev` includes |
| Generation and verification (`torenia synth evidence`, `synth instructions`, `synth verify`) | One GPU with about 96 GB of memory | vLLM installed on the runtime; the versions used are recorded in each run's `manifest.json` |
| Training, prediction with Transformers, averaging, the GGUF export and its parity check | One GPU (the default recipe peaks at about 35 GiB) | This repository's uv project with the `train` or `model` group, plus a llama.cpp checkout for the GGUF steps |

[mise](https://mise.jdx.dev/) pins uv and [Betterleaks](https://github.com/betterleaks/betterleaks) (`mise.toml`), and uv installs the locked Python environment:

```bash
mise install
mise run setup     # uv sync --locked --group docs, and the Git hooks (pre-commit)
mise run check     # ruff format and lint, mypy, pytest, the documentation build, and the secret scan
mise run test-all  # every test on CPU, those that need torch included (adds the train group)
uv run torenia synth settings --seed pilot --count 60 --output settings.jsonl
```

## Repository layout

- `src/torenia/synth/`: the synthesis pipeline, from fictional settings to accepted and shaped rows.
- `src/torenia/records/`: conversion of rows to training and evaluation records, and the `/v1/systemone` request.
- `src/torenia/training/`: the training loop, its loss, and the average of the weights of several runs.
- `src/torenia/evaluation/`: prediction, metrics, calibration and the comparison of runs and models.
- `src/torenia/export/`: the GGUF export and the parity check against llama-server.
- `src/torenia/decision/`: the decision model on its own: the prompt as in training, and the probabilities from a Transformers export.
- `docs/`: the documentation site: the design, the guides, the command and file reference, and `vocabulary.md`,
  the approved tables of fixed words as a sheet.
- `examples/`: short scripts that use the model: a llama-server request, a search loop, a Transformers export.
- `tests/`: CPU checks of the pipeline. `scripts/`: one split of synthetic data, the command reference of the
  documentation, and the secret scan.

## Acknowledgements

torenia builds on the work of others, with thanks to their authors:

- **[SearchJev](https://arxiv.org/abs/2610.05107)** (Cao et al., "SearchJev: A Fast and Calibrated System-1 Model for Search Agents"): the idea of a small, calibrated model that makes a search agent's short decisions, and the task design and the calibration ideas torenia follows. torenia uses none of SearchJev's weights, data or code.
- **[saihai](https://github.com/hotchpotch/saihai)** (Apache License 2.0): the prompt format, the readout of the candidate codes, the training loop and the way the decision metadata is put into a GGUF are adapted from it, and its chat template for the decision endpoint is used unchanged. [NOTICE.md](NOTICE.md) lists the adapted parts.
- **[llama.cpp](https://github.com/ggml-org/llama.cpp)** (MIT License): its server's `/v1/systemone` endpoint serves the model.
- **[Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-4B)** (Apache License 2.0): the base model and the family used for the teacher. NOTICE.md lists the other models that write and check the training data.
- **[Wikidata](https://www.wikidata.org/)** (CC0): facts about real entities in synthetic training states.

## License

Apache License 2.0. See [LICENSE](LICENSE), and [NOTICE.md](NOTICE.md) for the code adapted from saihai.
