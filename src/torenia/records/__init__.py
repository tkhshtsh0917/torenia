"""Convert accepted torenia rows (torenia-row-v1) into training and evaluation records.

A record follows the input that saihai's training code renders with the
`saihai-pplx-json-v1` protocol, so the same question can later be sent to
llama.cpp's `/v1/systemone` without any change.

The main question is one noul: true means the evidence already answers every
requirement of the question, so the agent can stop searching. Insufficient and
ambiguous (conflicting) states are both false.

Options:
- `--instructions`: the instruction and criteria texts come from a file written by a generator model
  (torenia.synth.instructions), one variant per record, chosen by a hash of the record ID. A variant
  marked `reversed` asks the opposite question (must the search go on?), and its target is flipped.
  Without the file the fixed texts below are used; those are for diagnostics only, not for training data.
- `--requirements all|one`: more noul records on the same state, asking whether one requirement of the
  question is backed by the evidence. `all` asks every requirement, `one` a single requirement per row
  (chosen by a hash), which keeps the main question in the majority. The answer comes from the
  construction, like the main label.
- `--polarity`: which variants of the main question to use. The default is `direct`; `reversed` gives the
  robustness layer, `all` mixes both.
- `--exclude-kinds`: leave contrast kinds out, to hold a kind back for dev and test.

    uv run torenia records --rows train.jsonl \\
        --instructions instr-train/instructions.jsonl --polarity all --output train.records.jsonl
"""

from __future__ import annotations

from .answers import answered
from .cli import build_parser, main, manifest
from .fixed import CRITERIA, INSTRUCTIONS, state_of, to_record, to_request
from .shapes import PLACEHOLDER, PROTOCOL, PROTOCOL_V2, QUESTION_ID, Record, Row, T, Variant
from .variants import choose, load_variants, record_of, requirement_records, to_records

__all__ = [
    "CRITERIA",
    "INSTRUCTIONS",
    "PLACEHOLDER",
    "PROTOCOL",
    "PROTOCOL_V2",
    "QUESTION_ID",
    "Record",
    "Row",
    "T",
    "Variant",
    "answered",
    "build_parser",
    "choose",
    "load_variants",
    "main",
    "manifest",
    "record_of",
    "requirement_records",
    "state_of",
    "to_record",
    "to_records",
    "to_request",
]
