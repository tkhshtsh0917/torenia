# Design

This page describes v0.1.0. The [relevance guide](guides/relevance.md) covers the v0.3.0 relevance model.

torenia answers one question for a search agent: does the evidence collected so far already answer every
requirement of the question, so that the agent can stop searching and answer? This page explains what is
decided, where the training data comes from, and how a model is checked. The guides say how to run each step.

## The decision

- **After a search has started.** The input is the question and the evidence the agent has collected, in the
  order it was shown. Whether to search at all is left to the agent or the RAG pipeline.
- **A probability, not a verdict.** The model returns the probability that the evidence answers the question.
  The agent stops when it reaches a threshold. The threshold decides how many searches are spent and how many
  answers are given too early, and it depends on the search the model is used with (see
  [calibrate](guides/calibrate.md)).
- **Every requirement, from the evidence alone.** A question can need several facts, a fact found through a
  second entity (a bridge), or two values to compare. Evidence that leaves one requirement open, that is about a
  near-miss entity, attribute, time or condition, or that contradicts itself does not answer the question.
  Knowledge the model may have about the world does not count.
- **Japanese text.** The model is trained on Japanese questions and text evidence only.
- **The yes/no (`noul`) decision only.** llama.cpp's endpoint also takes `choice` and `score` questions; the
  model answers them but was not trained on them.

## Where the training data comes from

Every training row is synthetic, about fictional entities, so the label never rests on facts about the world:

1. **A setting is drawn by a program** from a seed: the entities, their facts and values, which facts the
   question requires, and which facts each snippet must carry. The fixed words (entity types, attribute names)
   come from tables that a coding agent drafted and the maintainer read and approved in full
   ([vocabulary](vocabulary.md)).
2. **Self-hosted open-weight models write the text**: the question and the snippets that carry the facts. Each
   snippet is checked mechanically for its facts and values. No question, evidence text, instruction or label is written by
   a hosted model API.
3. **The label comes from the construction.** States are built in contrast groups: the same setting shown with
   every requirement supported, and with one contrast that makes it fall short. A twin asks another question
   over the same snippets, so the snippets alone cannot give the label away.
4. **Two verifier models judge every state blind.** With the rule the guide uses (`--rule constructed`), a
   state built as sufficient is set aside when every verifier says the search must go on; with the default
   (`--rule agree`), any verifier's disagreement sets it aside. A pair, and the square a setting forms with its
   twin, is kept or set aside whole. A generator never verifies its own text.
5. **The evidence gets the surface of real search results** (site names, titles, boilerplate, truncation),
   without changing what it states.

Before training, `torenia check overlap` makes sure the splits share no contrast group or evidence text, and
`torenia check shortcuts` makes sure that nothing but the evidence (the number of snippets, the question alone,
the kind of question) predicts the label.

## How a model is checked

- **A held-out synthetic split**, made the same way with its own seed and never trained on. `torenia score`
  reports, at a threshold, how many states are decided correctly, how many states that are not sufficient
  would stop (with an exact one-sided upper bound), and the group accuracy: the share of contrast groups in
  which every state is decided correctly. Most states of a group are easy, so a model that misses the one
  contrast that matters is seen here.
- **States from real searches**, labelled by people outside this repository, in the same record format.
  `torenia calibrate` fits a temperature and a threshold on them, and `torenia compare` compares two models on
  the same states by how well they rank them (AUC), with a paired bootstrap over questions.
- **The search loop itself.** The released model was also judged by what an agent ends up with, on recorded
  web searches: at a threshold where it spends the same number of searches on average, how many final answers
  are correct, and how many stops come before the evidence answers the question. These searches and their
  replay are not part of this repository.

The [model card](https://huggingface.co/tkhshtsh0917/torenia-4B/tree/19092b78bdeb9eefab055e9299c4afcca84ee799) gives the results of the released model on a held-out synthetic split
and on the search loop, how the threshold was set, and the limits found.
