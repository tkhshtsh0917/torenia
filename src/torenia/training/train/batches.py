"""The batches, the learning-rate schedule and the steps at which the validation loss is measured. Standard library only."""

from __future__ import annotations

import copy
import math
import random

from .recipe import Example, Json


def learning_rate_factor(step: int, total: int, warmup_ratio: float) -> float:
    """Linear warm-up, then a linear fall to a fifth of the rate."""
    warmup = max(1, int(total * warmup_ratio))
    remaining = max(0.0, 1 - max(0, step - warmup) / max(1, total - warmup))

    return min(1.0, (step + 1) / warmup) * (0.2 + 0.8 * remaining)


def validation_steps(total: int, count: int) -> set[int]:
    """Steps after which the validation loss is measured: spread evenly, always with the last one."""
    runs = min(total, count)
    return {math.ceil(total * i / runs) for i in range(1, runs + 1)}


def length_batches(rows: list[Example], size: int, seed: int) -> list[list[Example]]:
    """Batches of records of similar length: shuffled, sorted by length within blocks of 128, shuffled again."""
    order = list(rows)
    rng = random.Random(seed)
    rng.shuffle(order)

    batches: list[list[Example]] = []
    for i in range(0, len(order), 128):
        block = sorted(order[i : i + 128], key=lambda r: len(r["input_ids"]))
        batches.extend(block[j : j + size] for j in range(0, len(block), size))

    rng.shuffle(batches)
    return batches


def is_sufficient(example: Example) -> bool:
    answer: bool = example["probabilities"][1] >= 0.5
    return answer


def group_batches(rows: list[Example], seed: int) -> list[list[Example]]:
    """Batches of two records of the same group; every record is used once.

    Within a group, sufficient records are paired with insufficient ones as far as both last, and the
    rest are paired with each other. What is left over across groups (one record of a group with an
    odd count) is paired by length.
    """
    rng = random.Random(seed)
    by_group: dict[str, list[Example]] = {}
    for row in rows:
        by_group.setdefault(row["group"], []).append(row)

    batches: list[list[Example]] = []
    single: list[Example] = []

    for group in sorted(by_group):
        members = by_group[group]
        rng.shuffle(members)
        yes = [r for r in members if is_sufficient(r)]
        no = [r for r in members if not is_sufficient(r)]

        mixed = min(len(yes), len(no))
        batches.extend([a, b] for a, b in zip(yes[:mixed], no[:mixed], strict=True))

        rest = yes[mixed:] + no[mixed:]
        batches.extend(rest[i : i + 2] for i in range(0, len(rest) - 1, 2))
        if len(rest) % 2:
            single.append(rest[-1])

    single.sort(key=lambda r: len(r["input_ids"]))
    batches.extend(single[i : i + 2] for i in range(0, len(single), 2))

    rng.shuffle(batches)
    return batches


def shuffled_evidence(inp: Json, rng: random.Random) -> Json:
    """The input with its evidence in another order and the numbers rewritten to the new positions."""
    changed = copy.deepcopy(inp)
    evidence = changed["state"]["evidence"]
    rng.shuffle(evidence)

    for position, item in enumerate(evidence, 1):
        item["number"] = position

    return changed
