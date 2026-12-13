# Assets

The mark of torenia, its wordmark and the social preview of the repository, with the script that draws them.

The mark is a torenia seen from the front: two pale upper lobes, three deeper lower ones and the yellow of its
throat. The horizontal wordmark uses letter outlines, so it needs no installed font.

| File | Use |
| --- | --- |
| `logo.svg`, `logo.png` | the mark, and its 512 x 512 export |
| `wordmark.svg` | the mark and the name side by side, for the README; it follows the light or dark colour scheme |
| `social-preview.svg`, `social-preview.png` | 1280 x 640, for the repository's social preview |
| `../docs/assets/logo.svg`, `../docs/assets/favicon.svg` | the mark in the documentation: light lobes on the coloured header, and the favicon |
| `scripts/draw.py` | writes the five SVG files |

To draw them again (the caption of the preview needs the Inter font installed where the PNG is rendered):

```bash
python assets/scripts/draw.py --force
rsvg-convert -w 512 -h 512 assets/logo.svg -o assets/logo.png
rsvg-convert -w 1280 -h 640 assets/social-preview.svg -o assets/social-preview.png
```

The mark and the wordmark are the project's own drawings, under the same license as the code.
