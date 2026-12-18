"""Convert an export, add the decision metadata, and quantize."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from torenia.decision import read_contract

from .copying import embed
from .metadata import Json

QUANTIZATIONS = (
    "Q8_0",
    "Q6_K",
    "Q5_K_M",
    "Q5_K_S",
    "Q4_K_M",
    "Q4_K_S",
    "Q3_K_L",
    "Q3_K_M",
    "Q3_K_S",
    "Q2_K",
    "Q5_0",
    "Q4_0",
    "IQ4_XS",
    "IQ4_NL",
)


def sha256_of(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=sys.modules[__package__].__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--export", type=Path, required=True, help="export directory (torenia.decision)")
    parser.add_argument(
        "--llama-cpp", type=Path, required=True, help="llama.cpp checkout (see NOTICE.md for the commit)"
    )
    parser.add_argument("--quantize-binary", type=Path, help="default: build/bin/llama-quantize of the checkout")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--name", default="torenia-4b", help="file name stem of the GGUFs")
    parser.add_argument("--quantizations", nargs="*", default=["Q8_0", "Q6_K"], choices=QUANTIZATIONS)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--keep-raw", action="store_true", help="keep the GGUF from before the metadata was added")

    return parser


def tensor_shapes(reader: Any) -> dict[str, tuple[int, ...]]:
    # llama-quantize may spell out all four GGML dimensions, including trailing ones.
    shapes = {}
    for tensor in reader.tensors:
        dims = tuple(map(int, tensor.shape))
        if not 1 <= len(dims) <= 4 or min(dims) < 1:
            raise ValueError("invalid GGML dimensions")
        shapes[tensor.name] = dims + (1,) * (4 - len(dims))
    if not shapes or len(shapes) != len(reader.tensors):
        raise ValueError("empty or duplicate tensor names")
    return shapes


def quantize(args: argparse.Namespace, bf16: Path, binary: Path, gguf: Any) -> dict[str, Json]:
    """Quantize the BF16 GGUF into each kind, and check that the decision metadata and the tokenizer survived.

    Raises:
        ValueError: if the file type, decision fields, tokenizer or tensor layout do not match.
    """
    source = gguf.GGUFReader(bf16)
    shapes = tensor_shapes(source)
    file_type = source.get_field("general.file_type")
    if file_type is None or file_type.contents() != gguf.LlamaFileType.MOSTLY_BF16:
        raise ValueError("expected a BF16 source")
    kept = {k: f.contents() for k, f in source.fields.items() if ".decision." in k or k.startswith("tokenizer.")}
    artifacts = {bf16.name: dict(sha256=sha256_of(bf16), bytes=bf16.stat().st_size)}

    for kind in args.quantizations:
        path = bf16.parent / f"{args.name}-{kind}.gguf"
        subprocess.run([str(binary), str(bf16), str(path), kind, str(args.threads)], check=True)

        reader = gguf.GGUFReader(path)
        for key, value in kept.items():
            field = reader.get_field(key)
            if field is None or field.contents() != value:
                raise ValueError(f"{kind}: {key} changed in quantization")
        if tensor_shapes(reader) != shapes:
            raise ValueError(f"{kind}: tensor names or shapes changed")
        actual = reader.get_field("general.file_type")
        if actual is None or actual.contents() != getattr(gguf.LlamaFileType, "MOSTLY_" + kind):
            raise ValueError(f"{kind}: unexpected GGUF file type")

        artifacts[path.name] = dict(sha256=sha256_of(path), bytes=path.stat().st_size)

    return artifacts


def checked_arguments() -> tuple[argparse.Namespace, Path]:
    """The arguments, and the quantize binary they name. Exits with a message if they do not fit."""
    parser = build_parser()
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.name):
        parser.error("--name must be a file name stem")
    if args.threads < 1 or len(set(args.quantizations)) != len(args.quantizations):
        parser.error("--threads must be positive, and a quantization may be given once")

    binary = (args.quantize_binary or args.llama_cpp.resolve() / "build" / "bin" / "llama-quantize").resolve()
    if args.quantizations and not binary.is_file():
        parser.error("build llama-quantize, or give --quantize-binary")

    return args, binary


def convert(args: argparse.Namespace, export: Path, contract: Json, output: Path) -> tuple[Path, Any]:
    """Convert the export to a BF16 GGUF and add the decision metadata.

    Returns the file and llama.cpp's own `gguf` module, which reads and writes it.
    """
    upstream = args.llama_cpp.resolve()
    bf16 = output / f"{args.name}-BF16.gguf"
    raw = bf16.with_suffix(".raw.gguf")
    converter = upstream / "convert_hf_to_gguf.py"
    subprocess.run(
        [sys.executable, str(converter), str(export), "--outfile", str(raw), "--outtype", "bf16"], check=True
    )
    sys.path.insert(0, str(upstream / "gguf-py"))
    import gguf

    receipt = embed(raw, bf16, contract, gguf)
    bf16.with_suffix(".native.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if not args.keep_raw:
        raw.unlink()

    return bf16, gguf


def main() -> None:
    args, binary = checked_arguments()
    export = args.export.resolve()
    converter = args.llama_cpp.resolve() / "convert_hf_to_gguf.py"

    contract = read_contract(export)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)

    # 1. convert, 2. add the decision metadata, 3. quantize.
    bf16, gguf = convert(args, export, contract, output)
    artifacts = quantize(args, bf16, binary, gguf)

    record = dict(
        format="native-pplx-decider",
        quantizations=args.quantizations,
        imatrix=False,
        output_head="llama.cpp default mixed precision",
        export_hashes={p.name: sha256_of(p) for p in sorted(export.iterdir()) if p.is_file()},
        converter_sha256=sha256_of(converter),
        quantize_binary_sha256=sha256_of(binary) if args.quantizations else None,
        artifacts=artifacts,
    )
    (output / "gguf-export.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print("Exported:", ", ".join(artifacts))
