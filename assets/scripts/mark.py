"""The torenia mark, as SVG.

A torenia, the wishbone flower, seen from the front: two pale upper lobes and three deeper lower ones. Its
wishbone is cut out of the petals as a fork, the decision the model makes: the branch that ends in the yellow
dot stops, the one that ends in the ring searches on. Flat colours only, so that it reads on light and dark
backgrounds and at small sizes. Imported by ``make_logo.py`` and ``make_social_preview.py``.
"""

from __future__ import annotations

import math

COLOURS = ("#a996f2", "#6e52d8", "#4b30b0")  # upper, side and lower lobes, pale at the top
WHITE = ("#ffffff",) * len(COLOURS)  # for a coloured ground, such as the header of the documentation
SUN = "#f5c342"  # the stop dot
SIZE = 256
CX, CY, FORK = 128.0, 120.0, 1.55  # the centre of the flower and the scale of the fork


def lobe(cy: float, angle: float, length: float, width: float) -> str:
    """The path of one rounded lobe, from the centre outwards at ``angle`` degrees."""
    a = math.radians(angle)
    ux, uy = math.cos(a), math.sin(a)

    def at(s: float, t: float) -> str:
        return f"{CX + s * length * ux - t * width * uy:.1f},{cy + s * length * uy + t * width * ux:.1f}"

    return (
        f"M{at(0, 0)} C{at(0.18, 0.85)} {at(0.78, 1.25)} {at(1.0, 0.55)} "
        f"C{at(1.08, 0.18)} {at(1.08, -0.18)} {at(1.0, -0.55)} "
        f"C{at(0.78, -1.25)} {at(0.18, -0.85)} {at(0, 0)} Z"
    )


def fork_cut() -> str:
    """The fork, in black, for the mask that cuts it out of the petals: a stem, two branches, a dot and a ring."""
    s = FORK
    x, y = CX, CY
    branches = (
        f"M{x:g},{y + 44 * s:.1f} L{x:g},{y + 8 * s:.1f} "
        f"C{x:g},{y - 4 * s:.1f} {x - 14 * s:.1f},{y - 10 * s:.1f} {x - 19 * s:.1f},{y - 17 * s:.1f} "
        f"M{x:g},{y + 8 * s:.1f} "
        f"C{x:g},{y - 4 * s:.1f} {x + 14 * s:.1f},{y - 10 * s:.1f} {x + 18 * s:.1f},{y - 16 * s:.1f}"
    )
    return (
        f'<path d="{branches}" fill="none" stroke="#000000" stroke-width="15" '
        'stroke-linecap="round" stroke-linejoin="round"/>'
        f'<circle cx="{x + 25.5 * s:.1f}" cy="{y - 25.5 * s:.1f}" r="{10 * s:.1f}" fill="none" '
        f'stroke="#000000" stroke-width="{7 * s:.1f}"/>'
        f'<circle cx="{x - 25 * s:.1f}" cy="{y - 25 * s:.1f}" r="{15 * s:.1f}" fill="#000000"/>'
    )


def mark(
    x0: float = 0.0,
    y0: float = 0.0,
    scale: float = 1.0,
    colours: tuple[str, ...] = COLOURS,
    uid: str = "torenia",
) -> str:
    """The mark as an SVG group, in a ``SIZE`` x ``SIZE`` box placed at (x0, y0) and scaled.

    ``colours`` has one colour per row of lobes (upper, side, lower); ``uid`` names the mask, and must be unique
    within the document.
    """
    upper, side, lower = colours
    petals = [f'<path d="{lobe(CY - 2, angle, 106, 50)}" fill="{upper}"/>' for angle in (-125, -55)]
    petals += [f'<path d="{lobe(CY + 6, angle, 104, 47)}" fill="{side}"/>' for angle in (162, 18)]
    petals.append(f'<path d="{lobe(CY + 6, 90, 122, 58)}" fill="{lower}"/>')

    cut = f'<mask id="{uid}-fork"><rect width="{SIZE}" height="{SIZE}" fill="#ffffff"/>{fork_cut()}</mask>'
    dot = f'<circle cx="{CX - 25 * FORK:.1f}" cy="{CY - 25 * FORK:.1f}" r="{10.5 * FORK:.1f}" fill="{SUN}"/>'
    return "\n".join(
        [
            f'<g transform="translate({x0:g} {y0:g}) scale({scale:g})">',
            f"<defs>{cut}</defs>",
            f'<g mask="url(#{uid}-fork)">',
            *petals,
            "</g>",
            dot,
            "</g>",
        ]
    )
