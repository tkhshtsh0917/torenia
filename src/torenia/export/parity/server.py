"""Talking to llama-server and to llama.cpp's own template engine."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

from torenia.jsonl import lines as jsonl_lines
from torenia.records import QUESTION_ID


def post(url: str, body: dict[str, Any]) -> dict[str, Any]:
    """POST a JSON body and return the JSON response."""
    request = Request(
        url,
        data=json.dumps(body, ensure_ascii=False).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=600) as response:
        answer: dict[str, Any] = json.load(response)

    return answer


def logit(p: float, eps: float = 1e-7) -> float:
    """The log-odds of a probability, clipped away from 0 and 1."""
    p = min(max(p, eps), 1 - eps)
    return math.log(p / (1 - p))


def render_native(renderer: Path, template: Path, requests: list[dict[str, Any]]) -> list[str]:
    """Render every request with llama.cpp's template engine (native/render_systemone).

    Raises:
        RuntimeError: if the renderer returns a different number of prompts.
    """
    lines = []
    for request in requests:
        question = request["questions"][QUESTION_ID]
        payload = dict(state=request["state"], instructions=question["instructions"], criteria=question["criteria"])
        lines.append(json.dumps(payload, ensure_ascii=False))

    done = subprocess.run(
        [str(renderer), str(template)],
        input="\n".join(lines) + "\n",
        capture_output=True,
        text=True,
        check=True,
    )
    rendered = jsonl_lines(done.stdout)

    if len(rendered) != len(requests):
        raise RuntimeError("renderer returned a different number of prompts")

    return [json.loads(line) for line in rendered]
