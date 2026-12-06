"""Copying a GGUF with the decision metadata added, and checking that no tensor changed."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from .metadata import Json, decision_metadata


def tensor_digest(tensor: Any) -> str:
    return hashlib.sha256(memoryview(tensor.data).cast("B")).hexdigest()


def check_vocabulary(reader: Any, contract: Json) -> None:
    """Raises ValueError if the GGUF's vocabulary does not fit the contract."""
    tokens = reader.get_field("tokenizer.ggml.tokens").contents()
    if len(tokens) != contract["vocab_size"]:
        raise ValueError("the GGUF's vocabulary size differs from the contract's")
    pairs = zip(contract["codes"], contract["code_token_ids"], strict=True)
    if any(tokens[i] not in (code, "▁" + code) for code, i in pairs):
        raise ValueError("the GGUF's tokens for the codes differ from the contract's")


def write_copy(reader: Any, writer: Any, metadata: Json, gguf: Any) -> None:
    """Write the reader's fields with the metadata added or replaced, then its tensors unchanged."""
    for field in reader.fields.values():
        if field.name.startswith("GGUF.") or field.name == "general.architecture" or field.name in metadata:
            continue
        is_array = field.types[0] == gguf.GGUFValueType.ARRAY
        writer.add_key_value(field.name, field.contents(), field.types[0], field.types[-1] if is_array else None)

    for key, value in metadata.items():
        if isinstance(value, str):
            writer.add_string(key, value)
        elif isinstance(value, list):
            writer.add_array(key, value)
        elif isinstance(value, float):
            writer.add_float32(key, value)
        else:
            writer.add_uint32(key, value)

    for tensor in reader.tensors:
        writer.add_tensor_info(
            tensor.name, tensor.data.shape, tensor.data.dtype, tensor.data.nbytes, tensor.tensor_type
        )

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for tensor in reader.tensors:
        writer.write_tensor_data(tensor.data, tensor_endianess=reader.endianess)
    writer.close()


def tensor_hashes(reader: Any, copied: Any) -> dict[str, str]:
    """The hash of every tensor of the copy.

    Raises:
        ValueError: if a tensor of the copy differs from the original in name, type, shape or bytes.
    """
    if len(reader.tensors) != len(copied.tensors):
        raise ValueError("the number of tensors changed")

    hashes: dict[str, str] = {}
    for before, after in zip(reader.tensors, copied.tensors, strict=True):
        digest = tensor_digest(after)
        same = (
            before.name == after.name
            and before.tensor_type == after.tensor_type
            and before.shape.tolist() == after.shape.tolist()
            and tensor_digest(before) == digest
        )
        if not same:
            raise ValueError(f"tensor {before.name} changed in the copy")
        hashes[before.name] = digest

    return hashes


def embed(source: Path, destination: Path, contract: Json, gguf: Any) -> Json:
    """Copy a GGUF with the decision metadata added, and check that no tensor changed.

    Args:
        gguf: llama.cpp's `gguf` Python module.

    Raises:
        FileExistsError: if the destination exists.
        ValueError: if the GGUF's vocabulary does not fit the contract, or a tensor changed in the copy.
    """
    if destination.exists() or source.resolve() == destination.resolve():
        raise FileExistsError(destination)

    reader = gguf.GGUFReader(source)
    architecture = reader.get_field("general.architecture").contents()
    metadata = decision_metadata(contract, architecture)
    check_vocabulary(reader, contract)

    names_field = reader.get_field("tokenizer.chat_templates")
    names = names_field.contents() if names_field else []
    metadata["tokenizer.chat_templates"] = list(dict.fromkeys([*names, "systemone"]))

    writer = gguf.GGUFWriter(destination, architecture, endianess=reader.endianess)
    writer.data_alignment = reader.alignment
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        write_copy(reader, writer, metadata, gguf)
        hashes = tensor_hashes(reader, gguf.GGUFReader(destination))
    except BaseException:
        writer.close()
        destination.unlink(missing_ok=True)
        raise

    return dict(tensor_count=len(hashes), tensor_hashes=hashes, metadata=metadata)
