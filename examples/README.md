# Examples

Each script says in its first lines what it shows and how to run it. The [examples page](https://tkhshtsh0917.github.io/torenia/examples/) of the documentation walks through them.

| File | What it shows | Needs |
| --- | --- | --- |
| [`paired_search.py`](paired_search.py) | compare drafts with and without more evidence | [local GGUF, llama.cpp and saved data](../docs/guides/research.md#run-the-comparison-separately) |
| [`compare_rankings.py`](compare_rankings.py) | compare the top two and find which passages need a judgment | [Python only](../docs/guides/ranking-diff.md) |
| [`judged_rankings.json`](judged_rankings.json) | audit 24 fictional judgments across three questions | [Python only](../docs/guides/ranking-audit.md) |
| [`recover_passages.py`](recover_passages.py) | keep existing candidates and recover an opening year from static HTML | [Python only](../docs/guides/html-recovery.md) |
| [`review_claims.json`](review_claims.json) | split a booking answer into two claims with shared conditions | [inspect offline](../docs/guides/review.md#use-the-python-api) or [score with the general model](../docs/guides/review.md#split-an-answer-without-losing-conditions) |
| [`review_evidence.py`](review_evidence.py) | rank passages and queue claims for checking with the same model | [v0.3.0 review guide](../docs/guides/review.md) |
| [`select_passages.py`](select_passages.py) | keep one leader per requirement and show both score columns | [v0.3.0 relevance model](../docs/guides/selection.md), served or exported |
| [`rank_passages.py`](rank_passages.py) | rank Japanese passages for review, keeping every ID and original rank | [v0.3.0 relevance model](../docs/guides/relevance.md), served or exported |
| [`ask_llama_server.py`](ask_llama_server.py) | one stop-or-search question to a running llama-server, and the decision at a threshold | a llama-server with the GGUF |
| [`search_loop.py`](search_loop.py) | the decision inside a search loop: search, add the result, ask, stop or go on | a llama-server, or an export and the `model` group |
| [`decide_with_transformers.py`](decide_with_transformers.py) | the same decision from a Transformers export, without llama.cpp, and the prompt the model reads | an export and the `model` group |

Compare two rankings, audit a budget of 12 reviews or try HTML recovery. All three run without a server.

```bash
uv run --locked python examples/compare_rankings.py
uv run --locked torenia audit rankings --input examples/judged_rankings.json --details
uv run --locked python examples/recover_passages.py
```

Start [the v0.3.0 service](../docs/guides/relevance.md#try-two-passages) with `torenia serve general` for the following three examples.

```bash
uv run --locked python examples/select_passages.py --server http://127.0.0.1:8100 --check-server
uv run --locked python examples/review_evidence.py --server http://127.0.0.1:8100 --check-server
uv run --locked python examples/rank_passages.py --server http://127.0.0.1:8100 --check-server
```

For stopping, use the [pinned v0.1.0 model](../docs/guides/serve.md) on a separate server.

```bash
uv run python examples/ask_llama_server.py --check-server --threshold T
uv run python examples/search_loop.py --check-server --threshold T
uv run python examples/decide_with_transformers.py --export RUN/export --device cpu --show-prompt
```

`T` is the stop threshold of the [model card](https://huggingface.co/tkhshtsh0917/torenia-4B/tree/19092b78bdeb9eefab055e9299c4afcca84ee799), or one you chose on your own search with `torenia calibrate`.
The scripts import `torenia`; run them from a checkout where it is installed (`uv sync`).
