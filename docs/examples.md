# Examples

The scripts in [`examples/`](https://github.com/tkhshtsh0917/torenia/tree/main/examples) are short and
complete; each says in its first lines what it shows and how to run it.

## Would another search help?

Use [paired search](guides/research.md#collect-paired-answers-offline-experimental) to
review answers from a fixed local collection, including cases where the search stopped.
Run `uv run --locked python examples/paired_search.py --help` for the example options.

## Compare two rankings

Run `PYTHONPATH=src python3 -BS examples/compare_rankings.py` to see how
[partial judgments](guides/ranking-diff.md) can establish a loss before every passage is labeled.

## Audit saved rankings

From the checkout, run `uv run --locked torenia audit rankings --input examples/judged_rankings.json --details`.
The [audit guide](guides/ranking-audit.md) explains why two policies that both find five passages
can leave different questions without evidence.

## Recover passages from saved HTML

Run `uv run --locked python examples/recover_passages.py` for a
[local example](guides/html-recovery.md#try-two-library-pages) that recovers a missing
passage from a page-wide form. It uses two fictional pages and needs no model.

## Rank retrieved passages

With the v0.3.0 relevance model, [rank passages for review](guides/relevance.md) with
`examples/rank_passages.py`. It scores each passage independently and keeps the original rank and ID.

## Choose passages for two requirements

[Select up to two passages](guides/selection.md)
with `examples/select_passages.py` on the same relevance service.
Supply both requirements explicitly and inspect the two score columns.

## Check claims against a single source

[Review claims](guides/review.md) with `examples/review_evidence.py` on the same v0.3.0 instance.
The [booking example](guides/review.md#split-an-answer-without-losing-conditions) shows how to keep an
exception in two claims and track an unanswered question separately.

## Ask a running server

`ask_llama_server.py` sends one state to llama-server's `/v1/systemone` (see [serve](guides/serve.md)) and
prints the probability that the evidence answers the question, and the decision at `--threshold`:

```bash
uv run python examples/ask_llama_server.py --check-server --threshold T
uv run python examples/ask_llama_server.py --check-server --state state.json --threshold T
```

A state file holds `question` and `evidence`, a list of snippets with `source`, `title` and `text`, in the
order they were shown. The script numbers them from 1 and adds the instruction and the two criteria.

## Put it into a search loop

`search_loop.py` searches, adds the next result to the evidence, and asks the model, until the probability
reaches the threshold or `--rounds` searches were made. The search is a stand-in over three made-up pages, the
first of which does not answer the question:

```text
round 1: + 青谷市の図書館、改修へ  probability …  go on
round 2: + 市立図書館の沿革  probability …  stop
```

Replace `search` with your own retrieval. `--export` asks a Transformers export instead of a server.

## Without llama.cpp

`decide_with_transformers.py` loads an export with `torenia.decision.DecisionModel`, renders the prompt as in
training (`--show-prompt` prints it), and reads the probabilities of `false` and `true` from one forward pass.
It needs the `model` dependency group:

```bash
uv sync --locked --group model
uv run python examples/decide_with_transformers.py --export RUN/export --device cpu --show-prompt
```

For the v0.1.0 stop model, download its weights and pass that folder as the export:

```bash
hf download tkhshtsh0917/torenia-4B --revision 19092b78bdeb9eefab055e9299c4afcca84ee799 --local-dir ./stop-hf-010
uv run python examples/decide_with_transformers.py --export ./stop-hf-010 --device cuda
```

`T` is the stop threshold of the [model card](https://huggingface.co/tkhshtsh0917/torenia-4B/tree/19092b78bdeb9eefab055e9299c4afcca84ee799), or one you chose on your own search with
[`torenia calibrate`](guides/calibrate.md).
