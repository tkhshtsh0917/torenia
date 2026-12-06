"""The usable pieces of a setting, by role and requirement."""

from __future__ import annotations

from torenia.synth.settings import Setting

from .shapes import Role


class Pieces:
    """The snippets of a setting whose text passed every check, looked up by role and requirement."""

    def __init__(self, setting: Setting, role: dict[str, Role], ok: set[str]) -> None:
        self.role, self.ok = role, ok
        self.reqs = [r["id"] for r in setting["requirements"]]

    def by(self, wanted: str, requirement: str | None = None) -> list[str]:
        return [
            s
            for s, (r, q, *_) in self.role.items()
            if r == wanted and (requirement is None or q == requirement) and s in self.ok
        ]
