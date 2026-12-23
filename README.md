# ![torenia](assets/wordmark.svg)

torenia scores Japanese search evidence. Choose the model for the decision you need.

| Use case | Transformers | GGUF | Guide |
| --- | --- | --- | --- |
| Rank passages for review · v0.2.0 | [torenia-4B-relevance](https://huggingface.co/tkhshtsh0917/torenia-4B-relevance) | [Q8_0 recommended](https://huggingface.co/tkhshtsh0917/torenia-4B-relevance-GGUF) | [Rank passages](docs/guides/relevance.md) |
| Decide whether to stop searching · v0.1.0 | [torenia-4B](https://huggingface.co/tkhshtsh0917/torenia-4B) | [Stop model GGUF](https://huggingface.co/tkhshtsh0917/torenia-4B-GGUF) | [Serve the stop model](docs/guides/serve.md) |

## Rank Japanese passages with v0.2.0

Score each retrieved passage against one question. A passage that answers one part of the question can rank first
even when the other parts still need evidence. Use the ordering to prioritize human review. Check low ranks too,
and keep the final labeling decision with a reviewer.

From this checkout, use the Hugging Face CLI and a llama.cpp build with `/v1/systemone` (tested with build 13368).

```bash
hf download tkhshtsh0917/torenia-4B-relevance-GGUF torenia-4b-Q8_0.gguf SHA256SUMS --local-dir ./relevance-gguf
llama-server -m ./relevance-gguf/torenia-4b-Q8_0.gguf -c 2048 --parallel 1 \
  --flash-attn on --no-context-shift --host 127.0.0.1 --port 8100
```

Run the example in another terminal from the same checkout.

```bash
uv run --locked python examples/rank_passages.py --server http://127.0.0.1:8100
```

The passage with an opening year (`year`) should rank above a passage about a weekly closing day (`hours`).
The [relevance guide](docs/guides/relevance.md) includes the Transformers command, a JSON example and the
2,048-token input limit. Keep stop thresholds and prompts separate from ranking scores.

On 738 questions with both positive and negative judgments from Japanese MIRACL dev, Q8_0 ranked 7,663 judged
passages with **0.8324 MAP**. The same decision interface on the base model scored 0.7674. Reviewing the top half
per question would miss 175 of 1,594 positive passages. These results concern reranking a judged pool.
See the [evaluation and limits](docs/guides/relevance.md#evidence-for-this-use) before applying them elsewhere.

## Check evidence sufficiency with v0.1.0

Use the [v0.1.0 stop model](https://huggingface.co/tkhshtsh0917/torenia-4B-GGUF) to decide whether the
evidence covers the entire question. Follow the [serving guide](docs/guides/serve.md) for the server build
and the request format. Keep its 8,192-token context and threshold separate from the relevance service.

```bash
llama-server -hf tkhshtsh0917/torenia-4B-GGUF:Q8_0 -c 8192 --parallel 1 --flash-attn on --no-context-shift --port 8099
```

Stop when the returned probability reaches the threshold of the model card, and check that threshold on your own search ([docs/guides/calibrate.md](docs/guides/calibrate.md)). The default recipe targets this task. Each model card describes its own training mix. The checkout does not include the full training sets or reproduce either release end to end.

## Design

The following design describes the published v0.1.0 stop model.

- **Task:** evidence sufficiency as a yes/no (`noul`) decision, made after a search has started: stop and answer, or keep searching. Whether to search at all is left to the agent or RAG pipeline.
- **Model:** Qwen3.5-4B with a LoRA adapter and a head over option codes, trained with this repository's training loop (adapted from [saihai](https://github.com/hotchpotch/saihai); saihai is not a dependency).
- **Serving:** a GGUF file for [llama.cpp](https://github.com/ggml-org/llama.cpp)'s native `/v1/systemone` endpoint. The prompt template and a temperature are stored in the file's metadata. `torenia export gguf` writes the temperature of the export, which is 1 from training; the [model card](https://huggingface.co/tkhshtsh0917/torenia-4B) gives the recommended stop threshold and how it was set, and `torenia calibrate` fits a temperature and a threshold on your own labelled states.
- **Data:** every training row is synthetic. A program draws a fictional setting (entities, facts, values), and self-hosted open-weight models write the question and the evidence from it. The fixed words of a setting, such as entity types and attribute names, come from tables that a coding agent drafted and the maintainer read and approved in full ([docs/vocabulary.md](docs/vocabulary.md), `torenia synth vocabulary`). Labels come from how each row was constructed, and two other models point at defects. No question, evidence text, instruction or label is written by a hosted model API.
- **Evaluation:** `torenia score` reports the stop decision on a held-out synthetic split, with an exact one-sided upper bound on the false-stop rate. `torenia calibrate` and `torenia compare` read labelled states from real searches in the same record format; those states and their labels are made outside this repository.

Task design and calibration ideas follow [SearchJev](https://arxiv.org/abs/2610.05107). torenia does not use SearchJev's weights or data.

## The command

Every step is one command of `torenia` (`torenia --help` lists them):

| Step | Commands |
| --- | --- |
| Synthetic data | `torenia synth settings`, `twins`, `evidence`, `states`, `verify`, `accept`, `shape`, `instructions`, `vocabulary` |
| Checks of the data | `torenia check overlap`, `torenia check shortcuts` |
| Records and training | `torenia records`, `torenia train`, `torenia average` |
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
