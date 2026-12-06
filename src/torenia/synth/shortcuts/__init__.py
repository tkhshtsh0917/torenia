"""How much of the stop decision do surface rules and a linear text model already get right?

A diagnostic for accepted rows (torenia.synth.accept output), run on CPU. If string matching reaches the
accuracy of the trained model, the rows test string matching rather than sufficiency.

- verbatim: stop when every requirement's key, attribute and qualifier appear verbatim in one snippet.
- verbatim_unique: as verbatim, and no requirement is matched by two snippets (a conflict shows up as a
  second snippet with the same three strings).
- char_ngram_lr: a character 2-4-gram TF-IDF logistic regression trained on one split, tested on another.
  `question+evidence` sees everything the model sees; `evidence_only` cannot know what was asked.

The gates ask the same of four things that should say nothing about the label: the number of pieces, the
evidence without the question, the question without the evidence, and the kind of question. Each is scored
by the AUC it reaches on the test rows (0.5 is chance). Data built with one state per contrast kind fails
this: the number of pieces alone tells the label. With `--gate 0.55` the command exits with an error when
one of them is above that, so that such data is not trained on.

The evidence alone has a looser bound (0.60): a state without the answer shows one support fewer and one
other piece more, and even pairs with mirrored roles keep some of that. Twins (torenia.synth.twins) show
each set of evidence under two questions, once with either label, and remove most of it; what is left comes
from the pairs that no twin can form.

The rules read each requirement's strings from the setting, but every one of those strings is also
written in the question, so a model could extract them itself.

    uv run torenia check shortcuts --train train.jsonl --test dev.jsonl [--gate 0.55]
"""

from __future__ import annotations

from .cli import main
from .gates import EVIDENCE_BOUND, GATES, gates, text_models
from .measure import auc, scores
from .rules import Row, family, matches, read, text_of, verbatim, verbatim_unique

__all__ = [
    "EVIDENCE_BOUND",
    "GATES",
    "Row",
    "auc",
    "family",
    "gates",
    "main",
    "matches",
    "read",
    "scores",
    "text_models",
    "text_of",
    "verbatim",
    "verbatim_unique",
]
