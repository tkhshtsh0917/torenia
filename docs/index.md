---
hide:
  - navigation
  - toc
---

<div class="hero" markdown>

# torenia

Rank Japanese passages, select evidence for two requirements and review claims with one 4B model.

[Select passages](guides/selection.md){ .md-button .md-button--primary }
[Rank passages](guides/relevance.md){ .md-button }
[Review claims · preview](guides/review.md){ .md-button }
[Serve the stop model · v0.1.0](guides/serve.md){ .md-button }
[Calibrate on your search](guides/calibrate.md){ .md-button }

</div>

**Hugging Face migration** · Both default downloads now use v0.3.0.
[Move from v0.2.0](guides/relevance.md#move-from-v020) before 26 January 2027 at 09:00 UTC.
For [search stopping](guides/serve.md), pin `--revision v0.1.0` or the original commit.

**New in v0.8.1** · [Check which model you are running](guides/serve.md#start-it)
The stop and general models share a filename. `torenia serve` checks the GGUF against
the release digests before launch. Use `--check-server` in the examples to catch a
connection to the wrong service before sending evidence.

[Would another search help?](guides/research.md#collect-paired-answers-offline-experimental)
Record a sample of first searches, including cases where torenia stopped. Compare answers
before and after a local follow-up and review the citations without seeing the stop decision.
This experimental evaluation tool is opt-in. The models and default search behavior are unchanged.

[Compare two rankings](guides/ranking-diff.md) with partial judgments.
See which relevant passages entered or left the top results and whether a question
lost its last hit. Try the offline example without a model or server.

If you already have labels for every candidate, [audit a review budget](guides/ranking-audit.md)
to see which questions gain or lose evidence when you redistribute reviews.

[Recover passages from saved HTML](guides/html-recovery.md) when the standard
extractor returns nothing. This preview remains opt-in.

**For ranking, selection and review, use model revision v0.3.0.** Keep your existing v0.2.0 relevance or v0.3.0 files.
[Choose up to two passages](guides/selection.md) for two questions or [rank retrieved passages](guides/relevance.md) for a single Japanese question. The model looks for a
partial answer in each passage. Review the highest ranks first and audit low ranks for missed evidence.

With v0.1.0, the stop model returns the probability that the evidence already
answers every requirement of the question, so that an agent can stop searching and answer, or keep searching.
llama.cpp serves it as a GGUF file; a Transformers export is published too. The
[README](https://github.com/tkhshtsh0917/torenia/blob/main/README.md) gives the overview, the commands and the
setup, and [Design](design.md) explains what the model decides, where its training data comes from, and how it
is checked.

<div class="grid cards" markdown>

-   :material-sort-descending:{ .lg .middle } **Rank passages for review**

    ---

    Use the v0.3.0 relevance model with one Japanese question and a set of retrieved passages.

    [:octicons-arrow-right-24: Rank passages](guides/relevance.md)

-   :material-server:{ .lg .middle } **Ask whether to stop**

    ---

    Install or build llama.cpp's server, start it with the GGUF, and send a question with its evidence to the
    `/v1/systemone` endpoint. No Python is needed at serving time.

    [:octicons-arrow-right-24: Serve it with llama.cpp](guides/serve.md)

-   :material-tune-variant:{ .lg .middle } **Set the threshold on your search**

    ---

    Fit a temperature and a stop threshold on labelled states from the search you will use the model with,
    since one search engine's evidence can call for a different threshold than another's.

    [:octicons-arrow-right-24: Calibrate on your own search](guides/calibrate.md)

-   :material-sync:{ .lg .middle } **Put it in a search loop**

    ---

    Short, complete scripts: ask a running server, stop a search loop at the threshold, and use the export
    with Transformers instead of llama.cpp.

    [:octicons-arrow-right-24: Examples](examples.md)

-   :material-database-cog:{ .lg .middle } **Make the synthetic data**

    ---

    Settings drawn by a program, text written by self-hosted open-weight models, labels from the construction,
    two blind verifiers, and the checks before training.

    [:octicons-arrow-right-24: Make the synthetic data](guides/synthesize.md)

-   :material-school:{ .lg .middle } **Train**

    ---

    The default recipe: a LoRA on Qwen3.5-4B and a head over the candidate codes, four seeds on one GPU,
    and what each run writes.

    [:octicons-arrow-right-24: Train the decision model](guides/train.md)

-   :material-package-variant-closed:{ .lg .middle } **Average and export**

    ---

    Average the seeds in weight space, convert the export to GGUF, and check the served file against the
    export.

    [:octicons-arrow-right-24: Average and export to GGUF](guides/export.md)

-   :material-check-decagram:{ .lg .middle } **How a model is checked**

    ---

    A held-out synthetic split scored by contrast group, labelled states from real searches, and the search
    loop itself on recorded web searches.

    [:octicons-arrow-right-24: Design](design.md#how-a-model-is-checked)

-   :material-console:{ .lg .middle } **Commands**

    ---

    Every option of every command, as `torenia <command> --help` prints it.

    [:octicons-arrow-right-24: Commands](reference/cli.md)

-   :material-file-document-outline:{ .lg .middle } **Files and records**

    ---

    Rows, records, predictions, the export's contract and the GGUF metadata that every command reads and
    writes.

    [:octicons-arrow-right-24: Files and records](reference/formats.md)

</div>
