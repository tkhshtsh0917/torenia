---
hide:
  - navigation
  - toc
---

<div class="hero" markdown>

# torenia

Make a Japanese stop-or-search decision model for search agents: synthetic data that records how every row
was made, training, export to GGUF, and tools to set the stop threshold on your own search.

[Serve the model](guides/serve.md){ .md-button .md-button--primary }
[Calibrate on your search](guides/calibrate.md){ .md-button }
[Make the synthetic data](guides/synthesize.md){ .md-button }

</div>

Given a question and the evidence retrieved so far, the model returns the probability that the evidence already
answers every requirement of the question, so that an agent can stop searching and answer, or keep searching.
llama.cpp serves it as a GGUF file, and its Transformers export works without llama.cpp. No trained model is
published yet. The
[README](https://github.com/tkhshtsh0917/torenia/blob/main/README.md) gives the overview, the commands and the
setup, and [Design](design.md) explains what the model decides, where its training data comes from, and how it
is checked.

<div class="grid cards" markdown>

-   :material-server:{ .lg .middle } **Ask whether to stop**

    ---

    Build llama.cpp's server, start it with the GGUF, and send a question with its evidence to the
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

    The published recipe: a LoRA on Qwen3.5-4B and a head over the candidate codes, four seeds on one GPU,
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
