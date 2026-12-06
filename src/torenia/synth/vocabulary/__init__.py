"""The words that torenia.synth.settings puts into training text, as one sheet for the maintainer to approve.

Evidence and questions are written by the generator models, but the names of domains, attributes,
qualifiers, relations, places and sites come from tables in torenia.synth.settings, and those tables were
written by a coding agent. They may be used only after the maintainer has read and approved them. This
package prints the tables as a sheet, records an approval against their hash, and lets
torenia.synth.evidence refuse to run on tables that changed since.

    uv run torenia synth vocabulary --sheet docs/vocabulary.md   # write the sheet
    uv run torenia synth vocabulary --approve                    # the maintainer runs this after reading it
    uv run torenia synth vocabulary --check                      # exit 1 when the tables are not approved
"""

from __future__ import annotations

from .cells import joined, spec_text
from .cli import main
from .entities import domains_section, people_section, relations_section
from .language import dates_section, names_section, styles_section, wording_section
from .sheet import header, sheet
from .tables import APPROVAL, approved, digest, tables

__all__ = [
    "APPROVAL",
    "approved",
    "dates_section",
    "digest",
    "domains_section",
    "header",
    "joined",
    "main",
    "names_section",
    "people_section",
    "relations_section",
    "sheet",
    "spec_text",
    "styles_section",
    "tables",
    "wording_section",
]
