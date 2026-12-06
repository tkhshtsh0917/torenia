"""Scan the tracked files and the Git history with the pinned Betterleaks.

Only files that Git tracks or would add are scanned, so the ignored `runs/` and `private/` stay out of
it. Reports are redacted and written to the ignored `build/security/`. Detection is local: credentials
are not validated with their providers. A pattern scan cannot prove that no secret exists.

    mise run secrets
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

COMMON = [
    "--redact=100",
    "--no-banner",
    "--no-color",
    "--validation=false",
    "--exit-code=1",
    "--report-format=json",
]


def tracked_files() -> list[Path]:
    """Files Git tracks, plus new files it would add (ignored files are left out)."""
    listing = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=ROOT,
        text=True,
    )
    return [ROOT / name for name in listing.split("\0") if name and (ROOT / name).is_file()]


def main() -> None:
    """Fail on a version mismatch, a finding or a scanner error."""
    expected = tomllib.loads((ROOT / "mise.toml").read_text(encoding="utf-8"))["tools"]["betterleaks"]
    version = subprocess.check_output(["betterleaks", "version"], text=True).strip().removeprefix("v")
    if version != expected:
        raise SystemExit(f"Betterleaks {expected} required; got {version}. Run mise install.")

    reports = ROOT / "build" / "security"
    reports.mkdir(parents=True, exist_ok=True)
    # Settings in the environment could change the rules; the pinned defaults are used.
    environment = {k: v for k, v in os.environ.items() if not k.startswith(("BETTERLEAKS_", "GITLEAKS_"))}

    with tempfile.TemporaryDirectory(prefix="torenia-secrets-") as temporary:
        stage = Path(temporary)
        files = tracked_files()

        for path in files:
            destination = stage / path.relative_to(ROOT)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, destination)

        subprocess.run(
            ["betterleaks", "dir", str(stage), *COMMON, "--report-path", str(reports / "files.json")],
            cwd=stage,
            env=environment,
            check=True,
        )
        print(f"Files: {len(files)} scanned.")

    commits = subprocess.run(["git", "rev-list", "--all", "--count"], cwd=ROOT, capture_output=True, text=True)
    if commits.returncode != 0 or commits.stdout.strip() == "0":
        print("Git history: no commits yet.")
        return

    subprocess.run(
        [
            "betterleaks",
            "git",
            str(ROOT),
            "--log-opts=--all --full-history",
            *COMMON,
            "--report-path",
            str(reports / "history.json"),
        ],
        cwd=ROOT,
        env=environment,
        check=True,
    )


if __name__ == "__main__":
    main()
