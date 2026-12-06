"""Turn an export into the GGUF files llama.cpp serves at `/v1/systemone`.

1. Convert the export to a BF16 GGUF with llama.cpp's own `convert_hf_to_gguf.py`.
2. Add what the decision endpoint reads: the type `pplx-decider`, the longest input, the number of
   candidate codes, a temperature of 1 for every question type, and the template that renders the
   prompt as it was in training (`templates/systemone_pplx.jinja` with the contract's prefix and
   suffix). The tensors are copied unchanged, and every tensor's hash is checked after the copy.
3. Quantize with llama.cpp's `llama-quantize`, and check that the added metadata and the tokenizer
   survived.

`gguf-export.json` records the hashes of the export, the converter, the quantizer and every GGUF.

    uv run torenia export gguf --export RUN/export --llama-cpp /path/to/llama.cpp \\
        --output-dir RUN/gguf --name torenia-4b --quantizations Q8_0 Q6_K

Needs a llama.cpp checkout with `llama-quantize` built (developed against the commit named in NOTICE.md),
and the Python packages its converter needs. Adapted from saihai's `saihai/gguf.py`, `saihai/convert_gguf.py` and
`scripts/export_gguf.py` (https://github.com/hotchpotch/saihai, Apache-2.0, commit
4c84b1ab2f4017341183f09c579cf30955498b01), which made the same files; the template is saihai's,
unchanged. torenia does not import saihai.
"""

from __future__ import annotations

from .cli import QUANTIZATIONS, build_parser, main, quantize, sha256_of
from .copying import check_vocabulary, embed, tensor_digest, tensor_hashes, write_copy
from .metadata import CODE_PREFIX, TEMPLATE, Json, check_codes, checked_limits, decision_metadata, template_of

__all__ = [
    "CODE_PREFIX",
    "Json",
    "QUANTIZATIONS",
    "TEMPLATE",
    "build_parser",
    "check_codes",
    "check_vocabulary",
    "checked_limits",
    "decision_metadata",
    "embed",
    "main",
    "quantize",
    "sha256_of",
    "template_of",
    "tensor_digest",
    "tensor_hashes",
    "write_copy",
]
