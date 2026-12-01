"""Small deterministic retrieval over curated project scaffold examples."""
from __future__ import annotations

import json
import re
from importlib.resources import files
from typing import Any

_TOKEN_RE = re.compile(r"[a-z0-9+#.]+|[\u0600-\u06ff]+", re.IGNORECASE)


def _tokens(text: str) -> set[str]:
    return {token.casefold() for token in _TOKEN_RE.findall(text) if len(token) > 1}


def load_examples() -> list[dict[str, Any]]:
    resource = files("lionai").joinpath("data/catalog.jsonl")
    return [json.loads(line) for line in resource.read_text(encoding="utf-8").splitlines() if line.strip()]


def retrieve_examples(prompt: str, limit: int = 2) -> list[dict[str, Any]]:
    if limit < 1:
        return []
    query = _tokens(prompt)
    ranked = []
    for example in load_examples():
        corpus = " ".join([example["prompt"], *example["tags"]])
        score = len(query & _tokens(corpus))
        if score:
            ranked.append((score, example["id"], example))
    ranked.sort(key=lambda row: (-row[0], row[1]))
    return [row[2] for row in ranked[:limit]]


def format_examples(examples: list[dict[str, Any]]) -> str:
    blocks = []
    for example in examples:
        plan = {
            "project_name": example["project_name"],
            "summary": example["summary"],
            "files": [{"path": path, "kind": kind} for path, kind in example["files"]],
        }
        compact = json.dumps(plan, ensure_ascii=False, separators=(",", ":"))
        blocks.append(f"Example request: {example['prompt']}\nExample valid JSON plan: {compact}")
    return "\n\n".join(blocks)
