"""Draw the torenia mark, its horizontal wordmark and the social preview, as SVG.

    python assets/scripts/draw.py --force

Writes ``assets/{logo,wordmark,social-preview}.svg`` and ``docs/assets/{logo,favicon}.svg``. The mark is a
torenia seen from the front: two pale upper lobes, three deeper lower ones and the yellow of its throat. The
wordmark uses letter outlines, so it needs no installed font; only the caption of the preview is set in Inter.
Existing files are not overwritten unless ``--force`` is given.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INK, DEEP, PALE, SUN = "#120f2e", "#4b30b0", "#a996f2", "#f5c342"
DARK = "<style>@media (prefers-color-scheme:dark){.ink{fill:#fff}.deep{fill:#8f7af0}.pale{fill:#cfc5fb}}</style>"
CX, CY = 80.0, 78.0  # the centre of the flower in its 160-unit square
LOBE = (21.0, 44.0, 70.0, 24.0, 14.0)  # inner tip, widest point and end along the axis; half-widths there
CAPTION = "Stop-or-search decisions for Japanese search agents"

# The letters t, r, n and a on a 100-unit grid (x-height 24 to 102); o, e and i are built in ``wordmark``.
T = "M14 4 H28 V26 H46 V38 H28 V72 C28 84 34 88 46 87 V99.5 C24 103 14 92 14 73 V38 H0 V26 H14 Z"
R = "M146 26 H160 V38 Q167 22 188 25 V39 Q160 35 160 63 V100 H146 Z"
N = "M288 26 H302 V37 C315 15 354 20 354 55 V100 H340 V57 C340 28 302 30 302 59 V100 H288 Z"
A = (
    "M398 39 C408 27 418 24 431 24 Q463 24 463 54 V100 H450 V89 Q442 102 422 102 C387 102 384 56 424 56 "
    "H449 V54 C449 34 423 30 408 48 Z M449 67 H425 C403 67 405 90 424 90 Q449 90 449 67 Z"
)


def rounded(points: list[tuple[float, float]], radius: float = 4.5) -> str:
    """The path of a polygon whose corners are rounded with quadratic curves."""
    parts = []

    for index, (x, y) in enumerate(points):
        ends = []

        for ox, oy in (points[index - 1], points[(index + 1) % len(points)]):
            share = min(radius, math.hypot(ox - x, oy - y) / 2) / math.hypot(ox - x, oy - y)
            ends.append(f"{x + (ox - x) * share:.1f} {y + (oy - y) * share:.1f}")

        parts.append(f"{'L' if index else 'M'}{ends[0]} Q{x:.1f} {y:.1f} {ends[1]}")

    return " ".join(parts) + " Z"


def lobe(angle: float) -> str:
    """One five-sided lobe, pointing outwards from the centre at ``angle`` degrees."""
    tip, widest, end, half, half_end = LOBE
    ux, uy = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    corners = ((tip, 0.0), (widest, half), (end, half_end), (end, -half_end), (widest, -half))

    return f'<path d="{rounded([(CX + s * ux - t * uy, CY + s * uy + t * ux) for s, t in corners])}"/>'


def mark(pale: str = PALE, deep: str = DEEP, sun: str = SUN) -> str:
    """The flower: the diamond of the throat, the two upper lobes and the three lower ones."""
    throat = f'<rect x="68.5" y="66.5" width="23" height="23" rx="5" fill="{sun}" transform="rotate(45 80 78)"/>'
    upper = "".join(lobe(angle) for angle in (-126, -54))
    lower = "".join(lobe(angle) for angle in (162, 18, 90))

    return f'{throat}\n<g class="pale" fill="{pale}">{upper}</g>\n<g class="deep" fill="{deep}">{lower}</g>'


def ring(cx: float, bar: tuple[float, float] | None = None) -> str:
    """The letter o around ``cx``, or the letter e when ``bar`` gives the top and bottom of its crossbar."""
    if bar is None:
        return f"M{cx - 39} 63 a39 39 0 1 0 78 0 a39 39 0 1 0 -78 0 Z M{cx - 25} 63 a25 26.25 0 1 0 50 0 a25 26.25 0 1 0 -50 0 Z"

    top, bottom = bar
    outer = math.sqrt(39**2 - (bottom - 63) ** 2)
    below, above = (25 * math.sqrt(1 - ((y - 63) / 26.25) ** 2) for y in (bottom, top))
    cut = math.radians(40)  # where the open end of the e is cut

    return (
        f"M{cx + outer:.2f} {bottom} A39 39 0 1 0 {cx + 39 * math.cos(cut):.2f} {63 + 39 * math.sin(cut):.2f} "
        f"L{cx + 25 * math.cos(cut):.2f} {63 + 26.25 * math.sin(cut):.2f} A25 26.25 0 0 1 {cx - below:.2f} {bottom} Z "
        f"M{cx - above:.2f} {top} A25 26.25 0 0 1 {cx + above:.2f} {top} Z"
    )


def wordmark() -> str:
    """The word torenia as outlines, 463 units wide."""
    letters = (T, ring(93), R, ring(235, (56.5, 68.5)), N, "M372 26 H386 V100 H372 Z", A)
    paths = "".join(f'<path d="{d}"/>' for d in letters)

    return f'<g class="ink" fill="{INK}" fill-rule="evenodd">{paths}<circle cx="379" cy="8" r="9"/></g>'


def svg(width: int, height: int, drawing: str) -> str:
    """A whole SVG document of the given size."""
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img">\n<title>torenia</title>\n{drawing}\n</svg>\n'
    )


def drawings() -> dict[Path, str]:
    """Every file this script writes, with its content."""
    lockup = f'{mark()}\n<g transform="translate(174 28.6) scale(.88)">{wordmark()}</g>'
    preview = (
        f'<rect width="1280" height="640" fill="#ffffff"/>\n<g transform="translate(140 120) scale(1.7)">{lockup}</g>\n'
        f'<text x="640" y="478" text-anchor="middle" font-size="38" fill="#4a4863" '
        f'font-family="Inter, Helvetica, Arial, sans-serif">{CAPTION}</text>'
    )

    return {
        ROOT / "assets/logo.svg": svg(160, 160, mark()),
        ROOT / "assets/wordmark.svg": svg(588, 160, f"{DARK}\n{lockup}"),
        ROOT / "assets/social-preview.svg": svg(1280, 640, preview),
        ROOT / "docs/assets/logo.svg": svg(160, 160, mark(pale="#d6cdfc", deep="#ffffff")),
        ROOT / "docs/assets/favicon.svg": svg(160, 160, f"{DARK}\n{mark()}"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--force", action="store_true", help="overwrite the files that exist")
    args = parser.parse_args()
    files = drawings()

    if not args.force and any(path.exists() for path in files):
        parser.error("some of the files exist; pass --force to overwrite them")

    for path, content in files.items():
        path.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    main()
