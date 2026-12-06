"""Write the social preview of the repository (1280 x 640) as SVG: the mark, the name and a search that stops.

    python assets/scripts/make_social_preview.py assets/social-preview.svg
    rsvg-convert -w 1280 -h 640 assets/social-preview.svg -o assets/social-preview.png

The text is set in Inter, which has to be installed where the PNG is rendered. An existing file is not
overwritten unless ``--force`` is given.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from mark import COLOURS, SUN, mark

WIDTH, HEIGHT = 1280, 640
BACKGROUND = "#120f2e"
TEXT_X = 604
ROUNDS = (0.16, 0.29, 0.44, 0.58, 0.83)  # the probability after each round of search
THRESHOLD = 0.7


def search_rounds(base: int, width: int, height: int) -> list[str]:
    """One bar per round of search, rising until it crosses the dashed threshold; that round stops."""
    gap = width / len(ROUNDS)
    bar = gap * 0.42
    parts = []

    for index, value in enumerate(ROUNDS):
        x = TEXT_X + index * gap
        top = base - value * height
        colour = SUN if value >= THRESHOLD else COLOURS[1]
        parts.append(
            f'<rect x="{x:.1f}" y="{top:.1f}" width="{bar:.1f}" height="{value * height:.1f}" rx="4" fill="{colour}"/>'
        )

    line_y = base - THRESHOLD * height
    parts.append(
        f'<line x1="{TEXT_X}" y1="{line_y:.1f}" x2="{TEXT_X + width - gap + bar:.1f}" y2="{line_y:.1f}" '
        f'stroke="{SUN}" stroke-width="2" stroke-dasharray="7 6"/>'
    )
    parts.append(
        f'<text x="{TEXT_X + width - gap + bar + 12:.1f}" y="{line_y + 6:.1f}" font-family="Inter" '
        f'font-weight="500" font-size="19" fill="{SUN}">stop</text>'
    )
    return parts


def chips(y: int, labels: tuple[str, ...]) -> list[str]:
    """Outlined labels in a row."""
    parts, x = [], TEXT_X
    for label in labels:
        width = int(len(label) * 12.4 + 36)
        parts.append(
            f'<rect x="{x}" y="{y}" width="{width}" height="40" rx="20" fill="none" '
            f'stroke="{COLOURS[1]}" stroke-width="1.5"/>'
        )
        parts.append(
            f'<text x="{x + width / 2:g}" y="{y + 27}" text-anchor="middle" font-family="Inter" font-weight="500" '
            f'font-size="21" fill="#e4defd">{label}</text>'
        )
        x += width + 14
    return parts


def svg() -> str:
    """The whole SVG document of the preview."""
    text = 'font-family="Inter" font-size="31" fill="#cdc5f6"'
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}">',
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="{BACKGROUND}"/>',
        mark(x0=72, y0=84, scale=1.875),
        f'<text x="{TEXT_X - 4}" y="246" font-family="Inter Display" font-weight="700" font-size="136" '
        'letter-spacing="-3" fill="#ffffff">torenia</text>',
        f'<text x="{TEXT_X}" y="304" {text}>Stop-or-search decisions</text>',
        f'<text x="{TEXT_X}" y="344" {text}>for Japanese search agents</text>',
        *search_rounds(456, 520, 70),
        *chips(484, ("GGUF for llama.cpp", "Transformers", "Apache-2.0")),
        f'<text x="{TEXT_X}" y="580" font-family="Inter" font-size="21" fill="#948bd0">'
        "github.com/tkhshtsh0917/torenia</text>",
        "</svg>",
    ]
    return "\n".join(parts) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("out", type=Path, help="the SVG file to write")
    parser.add_argument("--force", action="store_true", help="overwrite the file if it exists")
    args = parser.parse_args()

    if args.out.exists() and not args.force:
        parser.error(f"{args.out} exists; pass --force to overwrite it")
    args.out.write_text(svg(), encoding="utf-8")


if __name__ == "__main__":
    main()
