"""What should say nothing about the label, and a character n-gram classifier, scored on held-out rows."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from .measure import auc, scores
from .rules import Row, text_of

EVIDENCE_BOUND = 0.60


def number_of_pieces(r: Row) -> str:
    return str(len(r["evidence"]))


def kind_of_question(r: Row) -> str:
    return str(r["question_kind"])


def evidence_alone(r: Row) -> str:
    return text_of(r, False)


def question_alone(r: Row) -> str:
    return str(r["question"])


GATES = {"number_of_pieces": number_of_pieces, "kind_of_question": kind_of_question}
"""Things known without reading a row's text. A row is scored by the share of sufficient train rows like it."""


def gates(train: list[Row], test: list[Row]) -> dict[str, float]:
    """How well each thing that should say nothing predicts the label: AUC on the test rows, at least 0.5."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    train = [r for r in train if r["label"] != "ambiguous"]
    test = [r for r in test if r["label"] != "ambiguous"]
    stop = [r["label"] == "sufficient" for r in test]
    out: dict[str, float] = {}

    for name, group in GATES.items():
        seen: defaultdict[str, list[int]] = defaultdict(lambda: [0, 0])
        for r in train:
            seen[group(r)][0] += r["label"] == "sufficient"
            seen[group(r)][1] += 1
        share = {k: a / n for k, (a, n) in seen.items()}
        out[name] = auc([(share.get(group(r), 0.5), y) for r, y in zip(test, stop, strict=True)])

    texts = {"evidence_alone": evidence_alone, "question_alone": question_alone}
    for name, text in texts.items():
        vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=2, sublinear_tf=True)
        x = vectorizer.fit_transform([text(r) for r in train])
        model = LogisticRegression(max_iter=2000, C=4.0).fit(x, [r["label"] == "sufficient" for r in train])
        scores_ = model.predict_proba(vectorizer.transform([text(r) for r in test]))[:, 1]
        out[name] = auc(list(zip(map(float, scores_), stop, strict=True)))

    return {k: round(max(v, 1 - v), 4) for k, v in out.items()}


def text_models(train: list[Row], test: list[Row]) -> dict[str, Any]:
    """Scores of a character n-gram classifier trained on the train rows: with and without the question."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    report = {}
    y = [r["label"] == "sufficient" for r in train]
    for name, with_question in (("char_ngram_lr question+evidence", True), ("char_ngram_lr evidence_only", False)):
        vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=2, sublinear_tf=True)
        x = vectorizer.fit_transform([text_of(r, with_question) for r in train])
        model = LogisticRegression(max_iter=2000, C=4.0).fit(x, y)

        predicted = model.predict(vectorizer.transform([text_of(r, with_question) for r in test]))
        report[name] = scores(test, [bool(p) for p in predicted])

    return report
