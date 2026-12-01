"""Offline utilities for measuring local-model project-planning quality."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .profiles import detect_profile
from .schema import ProjectPlan


def load_evaluation_cases(path: str | Path | None = None) -> list[dict[str, Any]]:
    source = Path(path) if path else Path(__file__).with_name("data") / "evaluation.jsonl"
    cases = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    for case in cases:
        if not {"prompt", "expected_profile", "required_paths"} <= case.keys():
            raise ValueError("Evaluation case is missing required fields.")
    return cases


def score_plan(plan: ProjectPlan, case: dict[str, Any], used_fallback: bool = False) -> dict[str, Any]:
    expected = set(case["required_paths"])
    actual = {entry.path.casefold() for entry in plan.files}
    found = {path for path in expected if path.casefold() in actual}
    profile_ok = detect_profile(case["prompt"]).key == case["expected_profile"]
    return {
        "schema_valid": True,
        "profile_match": profile_ok,
        "required_path_recall": len(found) / len(expected) if expected else 1.0,
        "required_paths_found": sorted(found),
        "required_paths_missing": sorted(expected - found),
        "file_count": len(plan.files),
        "used_fallback": used_fallback,
    }
