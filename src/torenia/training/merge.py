"""Merge the weights of several trained exports into one model (a uniform average, a "model soup").

Runs of the same recipe that differ only in the seed learn different weight changes, and their false
stops and missed stops differ from seed to seed. Averaging their weights gives one model of the same
shape, which is served like any single run: one GGUF, one forward pass.

The exports are merged models (base weights plus the LoRA change), so averaging them averages the
changes themselves. Averaging the LoRA factors A and B separately would not: the change is their product.

    uv run torenia average \\
        --exports RUN-s42/export RUN-s7/export RUN-s1/export RUN-s2/export --output SOUP

Needs torch and safetensors. The output is an export like its sources: every file
but `model.safetensors` is copied from the first export, after checking that all exports hold the same
bytes, and `merge.json` records the method, the sources and the hashes. Memory: one float32 copy of the
model (4 bytes per parameter) plus one export at a time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from torenia.outputs import refuse_existing

WEIGHTS = "model.safetensors"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def other_files(exports: list[Path]) -> list[str]:
    """The names of the files beside the weights, which every export must hold with the same bytes.

    Raises:
        ValueError: if an export differs from the first in such a file.
    """
    first = exports[0]
    others = sorted(f.name for f in first.iterdir() if f.is_file() and f.name != WEIGHTS)
    for export in exports[1:]:
        names = sorted(f.name for f in export.iterdir() if f.is_file() and f.name != WEIGHTS)
        if names != others or any((export / n).read_bytes() != (first / n).read_bytes() for n in others):
            raise ValueError(f"{export} and {first} differ in a file other than {WEIGHTS}")

    return others


def averaged(exports: list[Path]) -> dict[str, Any]:
    """The mean of every floating tensor, summed in float32 and cast back; other tensors must be equal.

    Raises:
        ValueError: if the exports differ in their tensor names, or a non-floating tensor differs.
    """
    import torch
    from safetensors.torch import load_file

    total: dict[str, Any] = {}
    dtypes: dict[str, Any] = {}
    for export in exports:
        tensors = load_file(str(export / WEIGHTS))
        if total and list(tensors) != list(total):
            raise ValueError(f"{export} has other tensor names than {exports[0]}")

        for name, tensor in tensors.items():
            if name not in total:
                dtypes[name] = tensor.dtype
                total[name] = tensor.to(torch.float32) if tensor.is_floating_point() else tensor
            elif tensor.is_floating_point():
                total[name] += tensor.to(torch.float32)
            elif not torch.equal(tensor, total[name]):
                raise ValueError(f"{name}: a non-floating tensor differs between exports")

    return {
        name: (tensor / len(exports)).to(dtypes[name]) if tensor.is_floating_point() else tensor
        for name, tensor in total.items()
    }


def merge(exports: list[Path], output: Path) -> dict[str, Any]:
    """Write the uniform average of the exports to `output` and return its record.

    Raises:
        ValueError: if the exports differ in their other files, their tensor names, or a non-floating tensor.
        FileExistsError: if the output exists; checked before any export is read.
    """
    from safetensors import safe_open
    from safetensors.torch import save_file

    if len(exports) < 2:
        raise ValueError("needs at least two exports")
    refuse_existing(output)

    others = other_files(exports)
    with safe_open(str(exports[0] / WEIGHTS), "pt") as f:
        metadata = f.metadata()
    merged = averaged(exports)

    output.mkdir(parents=True, exist_ok=False)
    for name in others:
        shutil.copy2(exports[0] / name, output / name)
    save_file(merged, str(output / WEIGHTS), metadata=metadata)

    record = dict(
        method="uniform average of the export weights, summed in float32 and cast back",
        exports=[str(e) for e in exports],
        export_sha256=[sha256_of(e / WEIGHTS) for e in exports],
        tensors=len(merged),
        sha256=sha256_of(output / WEIGHTS),
    )
    (output / "merge.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exports", type=Path, nargs="+", required=True, help="export directories")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    print(json.dumps(merge(args.exports, args.output)))


if __name__ == "__main__":
    main()
