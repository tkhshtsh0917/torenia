# Examples

Each script says in its first lines what it shows and how to run it. The [examples page](https://tkhshtsh0917.github.io/torenia/examples/) of the documentation walks through them.

| Script | What it shows | Needs |
| --- | --- | --- |
| [`rank_passages.py`](rank_passages.py) | rank Japanese passages for review, keeping every ID and original rank | [v0.2.0 relevance model](../docs/guides/relevance.md), served or exported |
| [`ask_llama_server.py`](ask_llama_server.py) | one stop-or-search question to a running llama-server, and the decision at a threshold | a llama-server with the GGUF |
| [`search_loop.py`](search_loop.py) | the decision inside a search loop: search, add the result, ask, stop or go on | a llama-server, or an export and the `model` group |
| [`decide_with_transformers.py`](decide_with_transformers.py) | the same decision from a Transformers export, without llama.cpp, and the prompt the model reads | an export and the `model` group |

```bash
uv run --locked python examples/rank_passages.py --server http://127.0.0.1:8100
uv run python examples/ask_llama_server.py --threshold T
uv run python examples/search_loop.py --threshold T
uv run python examples/decide_with_transformers.py --export RUN/export --device cpu --show-prompt
```

`T` is the stop threshold of the [model card](https://huggingface.co/tkhshtsh0917/torenia-4B), or one you chose on your own search with `torenia calibrate`.
The scripts import `torenia`; run them from a checkout where it is installed (`uv sync`).
