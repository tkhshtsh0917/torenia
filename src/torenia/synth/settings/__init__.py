"""Programmatic settings for synthetic sufficiency states (synthesis step 1).

A setting fixes everything that decides a label before any model writes text:
fictional entities, facts (entity, attribute, qualifier, value), which facts the
question requires, and which facts each evidence snippet must carry. Labels are
later derived from these assignments, never from a model's judgement.

Every fact role is explicit:
  support     satisfies one requirement exactly
  near_miss   looks like a requirement but differs in attribute, qualifier or entity, or states the
              value without the qualifier the question asks for (qualifier_dropped)
  conflict    same requirement as a support fact, different value
  correction  states the support value and says explicitly that the conflict value was corrected to it
  irrelevant  a true-looking fact that no requirement asks for
  variant     compare settings: a second value for one entity that does not change which is larger

Three forms of setting:
  classic   the entities are named in the question (single, multi, compare)
  bridge    the question names A only and asks for an attribute of the entity that a
            relation of A points to (「Aの運営元の従業員数」). r1 is the link, r2 the attribute; r2 holds
            only when the link is also shown.
  document  a classic single or multi setting whose main-entity facts are paragraphs of
            one long article, written in one piece. Removing a paragraph gives the contrast.

A setting is a pure function of its seed. Every draw from a random stream happens in a fixed order, so
do not reorder the calls on `rng`: the settings of earlier seeds would change.

    uv run torenia synth settings --seed pilot --count 60 --bridge 0.25 --document 0.25 --output settings.jsonl
"""

from __future__ import annotations

from .bridge import build_bridge
from .classic import build
from .cli import main
from .compare import comparisons, harmless_variant
from .document import as_document
from .domains import CLASSIC, COMPANY, DOMAINS
from .entities import entity, host_of, listed, mirrored, places, question_style, related
from .extras import extras
from .facts import fact_adder
from .make import make
from .names import FIRST, PLACE_FORMATS, REAL, SECOND, SERIES, TOWNS, VENUES
from .near import every_near_miss, near_miss
from .people import GIVEN, PEOPLE, RELATED, RELATIONS
from .shapes import (
    SCHEMA,
    SCHEMA_V3,
    AddFact,
    Attribute,
    DomainSpec,
    Entity,
    Fact,
    NumberSpec,
    Relation,
    Requirement,
    Setting,
    Snippet,
    Undrawable,
    ValueSpec,
)
from .sites import AFTER, ARTICLE_STYLES, BEFORE, BOILERPLATE, ENCYCLOPEDIA_HOST, HOSTS, READINGS, SITES, STYLES
from .surface import phrase, renderings, surface
from .values import other_value, parse_date, prefecture, show_date, value
from .wording import (
    ALIAS_RATE,
    ATTRIBUTE_ALIASES,
    COMPARE_STYLE,
    CORRECTION_RATE,
    DROP_RATE,
    EXCEEDS,
    KINDS,
    QUALIFIER_ALIASES,
    QUESTION_STYLES,
    REFERENCE,
    TITLE_ONLY_RATE,
)

__all__ = [
    "AFTER",
    "ALIAS_RATE",
    "ARTICLE_STYLES",
    "ATTRIBUTE_ALIASES",
    "AddFact",
    "Attribute",
    "BEFORE",
    "BOILERPLATE",
    "CLASSIC",
    "COMPANY",
    "COMPARE_STYLE",
    "CORRECTION_RATE",
    "DOMAINS",
    "DROP_RATE",
    "DomainSpec",
    "ENCYCLOPEDIA_HOST",
    "EXCEEDS",
    "Entity",
    "FIRST",
    "Fact",
    "GIVEN",
    "HOSTS",
    "KINDS",
    "NumberSpec",
    "PEOPLE",
    "PLACE_FORMATS",
    "QUALIFIER_ALIASES",
    "QUESTION_STYLES",
    "READINGS",
    "REAL",
    "REFERENCE",
    "RELATED",
    "RELATIONS",
    "Relation",
    "Requirement",
    "SCHEMA",
    "SCHEMA_V3",
    "SECOND",
    "SERIES",
    "SITES",
    "STYLES",
    "Setting",
    "Snippet",
    "TITLE_ONLY_RATE",
    "TOWNS",
    "Undrawable",
    "VENUES",
    "ValueSpec",
    "as_document",
    "build",
    "build_bridge",
    "comparisons",
    "entity",
    "every_near_miss",
    "extras",
    "fact_adder",
    "harmless_variant",
    "host_of",
    "listed",
    "main",
    "make",
    "mirrored",
    "near_miss",
    "other_value",
    "parse_date",
    "phrase",
    "places",
    "prefecture",
    "question_style",
    "related",
    "renderings",
    "show_date",
    "surface",
    "value",
]
