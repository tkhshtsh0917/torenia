"""Values of attributes: numbers, places and dates, and a value that differs from a given one."""

from __future__ import annotations

import datetime
import hashlib
import random
import re

from .entities import places
from .names import FIRST, PLACE_FORMATS, REAL, SECOND, TOWNS, VENUES
from .people import GIVEN
from .shapes import ValueSpec


def value(kind: str, spec: ValueSpec, rng: random.Random) -> str:
    """Draw a value of an attribute, written in its plain form."""
    if kind == "date":
        return f"{rng.randint(2030, 2045)}年{rng.randint(1, 12)}月{rng.randint(1, 28)}日"

    if kind == "number":
        assert isinstance(spec, tuple)
        unit, low, high, step = spec
        return f"{rng.randrange(low, high + 1, step)}{unit}"

    place = places(rng, 1)[0]
    if spec == "person":
        return place + rng.choice(GIVEN)
    if spec == "city":
        return PLACE_FORMATS["city"].format(prefecture=prefecture(place), place=place, town=rng.choice(TOWNS))

    return PLACE_FORMATS["venue"].format(place=place, venue=rng.choice(VENUES))


def prefecture(place: str) -> str:
    """The fictional prefecture of a fictional city.

    It depends on the city alone, so a city is always in the same prefecture, and it draws nothing
    from the random stream.
    """
    names = [a + b for a in FIRST for b in SECOND if a + b not in REAL and a + b != place]
    return names[int(hashlib.sha256(place.encode()).hexdigest()[:8], 16) % len(names)]


def parse_date(text: str) -> datetime.date:
    """Read a date written as 2041年3月5日."""
    match = re.match(r"(\d+)年(\d+)月(\d+)日", text)
    if match is None:
        raise ValueError(f"not a date: {text}")

    y, m, d = map(int, match.groups())
    return datetime.date(y, m, d)


def show_date(day: datetime.date) -> str:
    return f"{day.year}年{day.month}月{day.day}日"


def other_value(kind: str, spec: ValueSpec, old: str, rng: random.Random) -> str:
    """Draw values until one differs from `old`."""
    while (new := value(kind, spec, rng)) == old:
        pass

    return new
