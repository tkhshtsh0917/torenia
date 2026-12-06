"""How a twin changes the copy of its setting: which facts answer, and what the question asks."""

from __future__ import annotations

from torenia.synth.settings import Fact, Setting


def beside_the_point(fact: Fact) -> None:
    """The fact answers nothing the question asks any more."""
    fact["role"] = "irrelevant"
    for key in ("requirement", "near_miss"):
        fact.pop(key, None)


def swapped(twin: Setting, rid: str, was: Fact, now: Fact) -> None:
    """The twin asks the near miss `now` in place of the old answer `was`, which becomes its near miss."""
    requirement = next(r for r in twin["requirements"] if r["id"] == rid)
    # Everything that spoke to the old requirement is beside the point now, except the old answer.
    for fact in twin["facts"]:
        if fact.get("requirement") == rid and fact["id"] not in (was["id"], now["id"]):
            beside_the_point(fact)

    mirror = now["near_miss"]
    now.pop("near_miss")
    now["role"] = "support"
    was.update(role="near_miss", near_miss=mirror)

    requirement.update(entity=now["entity"], key=now["key"], attribute=now["attribute"], qualifier=now["qualifier"])
    if "phrase" in requirement:
        requirement["phrase"] = f"{twin['bridge']['refer']}の{now['qualifier']}{now['attribute']}"
    if mirror in ("entity", "related"):
        twin["entities"] = [now["entity"]]


def named(twin: Setting, was: Fact) -> None:
    """The twin names B and asks its attribute directly.

    The link and everything about it is beside the point, and the answer in the bridge's words no longer
    answers: it does not say that it speaks of B.
    """
    for fact in twin["facts"]:
        if fact.get("requirement") == "r1":
            beside_the_point(fact)
    was.update(role="near_miss", near_miss="descriptor", requirement="r2")

    about_b = dict(next(r for r in twin["requirements"] if r["id"] == "r2"))
    for key in ("via", "phrase"):
        about_b.pop(key, None)
    twin["requirements"] = [about_b]
    twin["kind"], twin["entities"] = "single", [about_b["entity"]]
    twin.pop("bridge")
