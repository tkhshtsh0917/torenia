"""States by kind of contrast, each from its own pieces (the `kinds` policy)."""

from __future__ import annotations

import random
from collections.abc import Iterator
from typing import Any

from torenia.synth.settings import Setting

from .labels import clean_snippets, roles
from .shapes import Role


def states(setting: Setting, record: dict[str, Any], rng: random.Random) -> Iterator[tuple[str, list[Any]]]:
    """Yield (kind, items shown) for one setting, one state per contrast kind; every snippet used must be clean."""
    ok = clean_snippets(record)
    role = roles(setting)

    if setting.get("form") == "document":
        yield from document_states(setting, ok, role, rng)
        return

    def by(wanted: str, requirement: str | None = None) -> list[str]:
        """Clean snippets with the given role, optionally for one requirement."""
        return [
            s for s, (r, q, *_) in role.items() if r == wanted and (requirement is None or q == requirement) and s in ok
        ]

    reqs = [r["id"] for r in setting["requirements"]]
    found = {r: by("support", r) for r in reqs}
    if any(not v for v in found.values()):
        return
    support = {r: v[0] for r, v in found.items()}

    # A qualifier-dropped near miss (`torenia-setting-v2`) gets its own contrast; the first near miss keeps its first role.
    dropped = {r: [n for n in by("near_miss", r) if role[n][2] == "qualifier_dropped"] for r in reqs}
    near = {r: [n for n in by("near_miss", r) if role[n][2] != "qualifier_dropped"] for r in reqs}
    conflict = by("conflict")
    correction = by("correction")
    irrelevant = by("irrelevant")
    base = [support[r] for r in reqs]

    # Sufficient: the supports alone, with an irrelevant snippet, with decoys.
    yield "clean", base

    if irrelevant:
        yield "with_irrelevant", base + [rng.choice(irrelevant)]

    # Dropped-qualifier snippets also appear as decoys beside full support, so their presence alone
    # does not mean "keep searching".
    decoys = [n for r in reqs for n in near[r] + dropped[r]]
    if decoys:
        yield "with_decoys", base + rng.sample(decoys, min(len(decoys), 2))

    # Insufficient: one requirement's support replaced by something that does not answer it.
    for r in reqs:
        rest = [support[q] for q in reqs if q != r]

        if near[r]:
            yield f"missing_{r}_to_{role[near[r][0]][2]}", rest + [near[r][0]]
        elif irrelevant:
            yield f"missing_{r}_to_irrelevant", rest + [rng.choice(irrelevant)]

        if dropped[r]:
            yield f"missing_{r}_to_qualifier_dropped", rest + [dropped[r][0]]

    # Conflict, and the same conflict settled by a correction.
    if conflict:
        yield "conflict", base + conflict

        fixed = [c for c in correction if role[c][1] == role[conflict[0]][1]]
        if fixed:
            # Count-matched with `conflict`: the same conflict, settled; then with the support replaced.
            yield "conflict_corrected", base + conflict + fixed

            settled = role[conflict[0]][1]
            yield "corrected_only", [support[q] for q in reqs if q != settled] + conflict + fixed

            # Nor does a correction notice alone mean "stop": another requirement can still be missing.
            others = [q for q in reqs if q != settled and near[q]]
            if others:
                q = rng.choice(others)
                kept = [support[p] for p in reqs if p != q]
                yield f"corrected_but_missing_{q}", kept + [near[q][0]] + conflict + fixed

    # Nothing useful, or nothing at all.
    if irrelevant and rng.random() < 0.5:
        yield "irrelevant_only", rng.sample(irrelevant, min(2, len(irrelevant)))

    if rng.random() < 0.25:
        yield "zero", []

    if setting["kind"] == "bridge":
        # B's attribute beside a fact about A that is not the link: both ends are present, the link is not.
        about_a = [s for s in irrelevant if role[s][3] == setting["requirements"][0]["key"]]
        if about_a:
            yield "missing_r1_link_absent", [support["r2"], rng.choice(about_a)]


def document_states(
    setting: Setting,
    ok: set[str],
    role: dict[str, Role],
    rng: random.Random,
) -> Iterator[tuple[str, list[Any]]]:
    """States of a document setting: (kind, items), an item being a snippet ID or (article ID, paragraphs).

    The article always keeps its frame (lead, background, closing). Contrasts remove a paragraph instead of
    rewriting text: the support paragraph (insufficient), or one that does not matter (still sufficient).
    """
    doc = setting["documents"][0]
    order = [p for p in doc["paragraphs"] if p in ok]
    frame = [p for p in doc["paragraphs"] if role[p][0] == "filler"]
    reqs = [r["id"] for r in setting["requirements"]]

    found = {r: [p for p in order if role[p][:2] == ("support", r)] for r in reqs}
    if doc["id"] not in ok or set(frame) - ok or any(not v for v in found.values()):
        return
    support = {r: v[0] for r, v in found.items()}

    near = {r: [p for p in order if role[p][:2] == ("near_miss", r)] for r in reqs}
    spare = [p for p in order if role[p][0] == "irrelevant"] + [p for p in frame if p not in (frame[0], frame[-1])]

    def outside(wanted: str) -> list[str]:
        """Clean snippets with the given role that are not part of the article."""
        return [s for s in role if s in ok and s not in doc["paragraphs"] and role[s][0] == wanted]

    def article(*without: str) -> tuple[str, list[str]]:
        """The article without the given paragraphs."""
        return (doc["id"], [p for p in order if p not in without])

    # The whole article, and the article without paragraphs that do not matter.
    yield "doc_full", [article()]

    if any(near.values()):
        yield "doc_trim", [article(*[n for v in near.values() for n in v])]

    yield "doc_less_irrelevant", [article(rng.choice(spare))]

    # The article without a paragraph that supports a requirement.
    for r in reqs:
        yield f"doc_without_{r}", [article(support[r])]
        if near[r]:
            yield f"doc_without_{r}_trim", [article(support[r], *near[r])]

    # Snippets from other sites beside the article.
    sibling = [s for s in outside("near_miss") if role[s][2] == "entity"]
    if sibling:
        s = rng.choice(sibling)
        requirement = role[s][1]
        assert requirement is not None
        yield "doc_full_with_sibling", [article(), s]
        yield f"doc_without_{requirement}_with_sibling", [article(support[requirement]), s]

    dropped = [s for s in outside("near_miss") if role[s][2] == "qualifier_dropped"]
    if dropped:
        s = rng.choice(dropped)
        requirement = role[s][1]
        assert requirement is not None
        yield f"doc_without_{requirement}_with_dropped", [article(support[requirement]), s]

    conflict = outside("conflict")
    if conflict:
        yield "doc_conflict", [article()] + conflict

        conflicted = role[conflict[0]][1]
        assert conflicted is not None
        fixed = [c for c in outside("correction") if role[c][1] == conflicted]
        if fixed:
            yield "doc_conflict_corrected", [article()] + conflict + fixed
            yield "doc_corrected_only", [article(support[conflicted])] + conflict + fixed
