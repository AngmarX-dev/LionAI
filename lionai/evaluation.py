"""Offline quality metrics for held-out project scaffold prompts."""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from typing import Any

from .profiles import detect_profile
from .schema import ProjectPlan


def load_evaluation_cases(path: str | Path | None = None) -> list[dict[str, Any]]:
    source = Path(path) if path else Path(__file__).with_name("data") / "evaluation_blind.jsonl"
    cases = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    for index, case in enumerate(cases, start=1):
        if not {"prompt", "expected_profile", "required_paths"} <= case.keys():
            raise ValueError(f"Evaluation case {index} is missing required fields.")
        if not isinstance(case["required_paths"], list):
            raise ValueError(f"Evaluation case {index} required_paths must be a list.")
    return cases


def score_plan(plan: ProjectPlan, case: dict[str, Any], used_fallback: bool = False) -> dict[str, Any]:
    expected = set(case["required_paths"])
    actual_paths = [entry.path for entry in plan.files]
    actual = {path.casefold() for path in actual_paths}
    found = {path for path in expected if path.casefold() in actual}

    exact_duplicates: set[str] = set()
    case_collisions: set[str] = set()
    seen: dict[str, str] = {}
    kinds = {entry.path.casefold(): entry.kind for entry in plan.files}
    for path in actual_paths:
        key = path.casefold()
        if key in seen:
            if seen[key] == path:
                exact_duplicates.add(path)
            else:
                case_collisions.update((seen[key], path))
        else:
            seen[key] = path

    file_ancestors: set[str] = set()
    for path in actual_paths:
        parent = path.casefold()
        while "/" in parent:
            parent = parent.rsplit("/", 1)[0]
            if kinds.get(parent) == "file":
                file_ancestors.add(parent)
    structural_valid = not (exact_duplicates or case_collisions or file_ancestors)

    return {
        "schema_valid": True,
        "structural_valid": structural_valid,
        "profile_match": detect_profile(case["prompt"]).key == case["expected_profile"],
        "required_path_recall": len(found) / len(expected) if expected else 1.0,
        "required_paths_found": sorted(found),
        "required_paths_missing": sorted(expected - found),
        "exact_duplicates": sorted(exact_duplicates),
        "case_collisions": sorted(case_collisions),
        "file_ancestors": sorted(file_ancestors),
        "file_count": len(plan.files),
        "used_fallback": used_fallback,
    }


def evaluate_fallback(cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate the deterministic offline planner; never calls a model endpoint."""
    from .planner import fallback_plan

    results = []
    for case in cases:
        plan = fallback_plan(case["prompt"])
        results.append({
            "prompt": case["prompt"],
            "expected_profile": case["expected_profile"],
            "detected_profile": detect_profile(case["prompt"]).key,
            "metrics": score_plan(plan, case, used_fallback=True),
        })

    metrics = [item["metrics"] for item in results]
    return {
        "evaluation": "held-out deterministic fallback",
        "scope_note": "Scores the deterministic profile-and-retrieval fallback only; it does not measure neural GGUF generation quality.",
        "case_count": len(results),
        "profile_accuracy": mean(item["profile_match"] for item in metrics) if metrics else 0.0,
        "mean_required_path_recall": mean(item["required_path_recall"] for item in metrics) if metrics else 0.0,
        "structural_valid_rate": mean(item["structural_valid"] for item in metrics) if metrics else 0.0,
        "total_generated_paths": sum(item["file_count"] for item in metrics),
        "cases": results,
    }
