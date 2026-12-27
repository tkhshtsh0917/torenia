# Licensing and third-party references

torenia

Copyright 2026 The torenia contributors.

torenia is licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) for the terms. This notice provides attribution and does not modify the license.

Parts of torenia are adapted from [saihai](https://github.com/hotchpotch/saihai) (Apache License 2.0), at commit `4c84b1ab2f4017341183f09c579cf30955498b01`:

- `src/torenia/decision/`: the prompt serialization (`prompt.py`) and the readout of the candidate codes (`model.py`), from `saihai/protocol.py` and `saihai/model.py`.
- `src/torenia/training/train/`: the training loop, the model wrapper, the batching, the learning-rate schedule and the export, from saihai's training code.
- `src/torenia/training/losses.py`: the soft-target cross entropy, from `saihai/training_model.py` (`soft_ce`); `tests/test_losses.py` keeps saihai's two lines of it to compare against.
- `src/torenia/export/gguf/`: the embedding of the decision metadata in a GGUF, from `saihai/gguf.py`, `saihai/convert_gguf.py` and `scripts/export_gguf.py`.
- `src/torenia/export/templates/systemone_pplx.jinja`: saihai's chat template for the decision endpoint, unchanged.

torenia does not import saihai.

`src/torenia/export/native/render_systemone.cpp` is torenia's own program. It is built against [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT License) and follows the way its server builds the template input (`tools/server/server-decision.cpp`); no llama.cpp source is bundled. The GGUF export and the parity check were developed against llama.cpp commit `1014775c8a10e52d2cc3189a13d3b9437fa0213c`.

PyTorch, Transformers, PEFT, safetensors, scikit-learn and vLLM are installed as separate dependencies. They retain their own licenses and notices; their source distributions are not bundled in torenia's wheel or source archive.

The task design and the calibration ideas follow SearchJev ([arXiv:2610.05107](https://arxiv.org/abs/2610.05107)). torenia uses neither its weights nor its data, and none of its code is bundled.

Models named in the code and the documentation are not distributed with torenia. A model made with the default recipe is Qwen3.5-4B with trained weights merged in, and its training data is written and checked by the models below. The v0.1.0 stop model, [torenia-4B](https://huggingface.co/tkhshtsh0917/torenia-4B/tree/v0.1.0), is also Qwen3.5-4B with trained weights merged in; besides the data written by these models, part of its training targets are the outputs of a teacher trained the same way on Qwen3.5-9B, and the facts of its states about real entities come from [Wikidata](https://www.wikidata.org/) (CC0 1.0). Their licenses as published by their authors on 2026-12-06 (Qwen3.5-9B: 2026-12-16):

| Model | Role | License |
| --- | --- | --- |
| [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | base model | Apache License 2.0 |
| [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | base of the teacher of the released model | Apache License 2.0 |
| [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it) | writes the questions, the evidence and the instruction wordings | Apache License 2.0 |
| [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | verifier; writes the instruction wordings of the evaluation splits | Apache License 2.0 |
| [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | verifier | Apache License 2.0, with Thinking Machines' [Model Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/) |

The v0.2.0 relevance weights are now distributed as
[torenia-4B v0.3.0](https://huggingface.co/tkhshtsh0917/torenia-4B/tree/v0.3.0) and its
[GGUF variants](https://huggingface.co/tkhshtsh0917/torenia-4B-GGUF/tree/v0.3.0).
The v0.2.0 text model merges four fine-tuned Qwen3.5-4B runs. It uses synthetic decisions,
including teacher targets and earlier verified examples, as documented on the model cards.
The GGUFs carry the saihai decision template. The v0.2.0 conversion used the llama.cpp commit above
and [v1.2.0](https://github.com/ggml-org/llama.cpp/tree/7b923e60af99239b876f33c192b736623ab573cf)
for the additional quantizations. [MIRACL](https://huggingface.co/datasets/miracl/miracl) and its
[corpus](https://huggingface.co/datasets/miracl/miracl-corpus) were used for evaluation only.

Check the licenses yourself before using these models or publishing a model trained from them; this table is not legal advice.
