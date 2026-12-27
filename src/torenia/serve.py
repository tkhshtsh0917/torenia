"""Start a local llama-server with a released GGUF for an explicit task."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import NamedTuple
from urllib.request import urlopen


class Profile(NamedTuple):
    version: str
    context: int
    port: int


PROFILES = {"stop": Profile("v0.1.0", 8192, 8099), "general": Profile("v0.3.0", 2048, 8100)}

# tkhshtsh0917/torenia-4B-GGUF SHA256SUMS, revisions d4cd8e66e0bec4270e2517388f24dc14d1a7a435
# and v0.3.0. Never trust the filename or a manifest next to the user's file.
DIGESTS = {
    "stop": {
        "BF16": "3d97a7aecd3365d100b57fb3da723058268e64c134473a8926704a1c87abef16",
        "Q8_0": "63bd86adbc006d3c9a44f24742acafb38743c8a554c026a3e7bad4e2f921c9d5",
    },
    "general": {
        "BF16": "6520289e8798c330d94358946c799f09770d7d94c7d939bfd6a2f7ac38208345",
        "IQ4_NL": "cc0f5e3059b2a72738f0c7d5f1cde065af31d0e34a7212790532dbce5a674520",
        "IQ4_XS": "37f5e85f2fa4521d6f9af02b2e1aa579539a7ad4b4ae79a724c82c0409f2bd3b",
        "Q2_K": "0b4cbaa5866a8a288fa93b589023ca9973f764f3c90f702920a84f5fab6d7cf7",
        "Q3_K_L": "cc00dc8d1165b14f16c461b519acbb36a185f0519610adc9559a5abe157ca44d",
        "Q3_K_M": "0d07679170894756e4e3d2bdba15b96912c29b8a48f63fce412480501aa7a6fd",
        "Q3_K_S": "75e32d3f96439dd8d32352ca3d0801c068e73343f6bcabd8aa6d85560628c544",
        "Q4_0": "647ebe4e00812dcdfafeed1563c3a70c4e815fb4a68866d342cfcd3b2bf6e746",
        "Q4_K_M": "b5ea4212f82f7662347894ef5f6d8b21fa12ccd6a32dbdd77128a1817aeee9ae",
        "Q4_K_S": "aae8733d8d3b8abdef5f9c9f1190c4559604fa78147d5e718ae762e1fff8a66c",
        "Q5_0": "776a0538308aac80372378fbb9eed37ac2992382bd5446d26829bf08321414c9",
        "Q5_K_M": "1c83c92183f1302fe8798a8d744b65e605d45be359b7a27ddf6844ec83c4c03a",
        "Q5_K_S": "7b4a72e3471eef9e81e2553803ef0b3e88cd85034b2e7525da253a828b9c8e42",
        "Q6_K": "2ce6d8b049eeb8a55098ef178607ed2181958c269ffc1a691fcfc38785ce26fe",
        "Q8_0": "9589aec994789995d52fc260c75d904c5152ee909cc574b60abc91a5693e70b5",
    },
}


def alias(role: str, quant: str) -> str:
    return f"torenia-{role}-{PROFILES[role].version}-{quant}"


def identify(model: Path, role: str) -> str:
    if not model.is_file():
        raise ValueError(f"expected a regular GGUF file at {model}")
    with model.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    for actual, variants in DIGESTS.items():
        for quant, expected in variants.items():
            if digest == expected:
                if actual != role:
                    raise ValueError(f"found {alias(actual, quant)}, expected {role} {PROFILES[role].version}")
                return alias(role, quant)
    raise ValueError(f"unrecognized GGUF SHA-256 {digest}. Check the pinned revision and download integrity.")


def check_server(server: str, role: str) -> None:
    """Check the launcher's advertised role once. A server can self-report any alias."""
    try:
        with urlopen(server.rstrip("/") + "/v1/models", timeout=10) as response:
            payload = json.load(response)
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot check the {role} server via /v1/models: {exc}") from exc
    models = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(models, list) or len(models) != 1 or not isinstance(models[0], dict):
        raise ValueError("expected a single model in /v1/models")
    name = models[0].get("id")
    if name not in [alias(role, quant) for quant in DIGESTS[role]]:
        raise ValueError(f"expected a server started with 'torenia serve {role}', got model {name!r}")


def require_server(parser: argparse.ArgumentParser, server: str | None, role: str) -> None:
    if not server:
        parser.error("server check requires a llama-server URL and cannot be used with --export")
    try:
        check_server(server, role)
    except ValueError as exc:
        parser.error(str(exc))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "role", choices=PROFILES, help="stop for sufficiency, general for ranking, selection and review"
    )
    parser.add_argument("model", type=Path, help="path to the released GGUF")
    parser.add_argument("--check-only", action="store_true", help="verify the file without starting llama-server")
    args = parser.parse_args()
    profile = PROFILES[args.role]
    try:
        model = args.model.resolve(strict=True)
        name = identify(model, args.role)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))

    print(f"Verified {name} ({model})", flush=True)
    if args.check_only:
        return
    overrides = sorted(k for k in os.environ if k.startswith("LLAMA_ARG_"))
    if overrides:
        parser.error("unset llama-server argument overrides before launch: " + ", ".join(overrides))
    command = [
        "llama-server",
        "-m",
        str(model),
        "--alias",
        name,
        "-c",
        str(profile.context),
        "--parallel",
        "1",
        "--flash-attn",
        "on",
        "--no-context-shift",
        "--host",
        "127.0.0.1",
        "--port",
        str(profile.port),
    ]
    try:
        os.execvp(command[0], command)
    except OSError as exc:
        parser.error(f"cannot start llama-server from PATH: {exc}")
