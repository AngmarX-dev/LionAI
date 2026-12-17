from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


def _normalise_prompt(value: str) -> str:
    return re.sub(r"\\s+", " ", value.casefold()).strip()


def validate_benchmark(benchmark_path: str | Path, seeds_path: str | Path) -> dict[str, Any]:
    seeds = [json.loads(line) for line in Path(seeds_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    seed_prompts = {
        _normalise_prompt(prompt)
        for seed in seeds
        for language in ("fa", "en")
        for prompt in seed.get(language, [])
        if isinstance(prompt, str)
    }
    seed_technologies = {str(seed.get("technology", "")).casefold() for seed in seeds}
    ids: set[str] = set()
    prompts: set[str] = set()
    projects: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    errors: list[str] = []
    rows = [json.loads(line) for line in Path(benchmark_path).read_text(encoding="utf-8").splitlines() if line.strip()]

    for index, row in enumerate(rows, 1):
        case_id = row.get("id")
        project_id = row.get("project_id")
        language = row.get("language")
        prompt = row.get("prompt")
        technology = str(row.get("technology", "")).casefold()
        groups = row.get("required_path_groups")
        if not isinstance(case_id, str) or not case_id or case_id in ids:
            errors.append(f"row {index}: missing or duplicate id")
        else:
            ids.add(case_id)
        if language not in ("fa", "en"):
            errors.append(f"row {index}: language must be fa or en")
        if not isinstance(project_id, str) or not project_id:
            errors.append(f"row {index}: missing project_id")
        if not isinstance(prompt, str) or not prompt.strip():
            errors.append(f"row {index}: empty prompt")
        else:
            normalized = _normalise_prompt(prompt)
            if normalized in prompts:
                errors.append(f"row {index}: duplicate benchmark prompt")
            if normalized in seed_prompts:
                errors.append(f"row {index}: prompt overlaps curated training seed")
            prompts.add(normalized)
        if not isinstance(groups, list) or not groups or any(
            not isinstance(group, list) or not group or any(not isinstance(anchor, str) or not anchor for anchor in group)
            for group in groups
        ):
            errors.append(f"row {index}: invalid required_path_groups")
        if technology in seed_technologies:
            errors.append(f"row {index}: benchmark technology already occurs in curated seeds")
        if project_id and language in ("fa", "en"):
            if language in projects[project_id]:
                errors.append(f"row {index}: duplicate language for project {project_id}")
            projects[project_id][language] = row

    for project_id, variants in projects.items():
        if set(variants) != {"fa", "en"}:
            errors.append(f"project {project_id}: requires exactly one fa and one en case")
        elif variants["fa"].get("required_path_groups") != variants["en"].get("required_path_groups"):
            errors.append(f"project {project_id}: language variants must share evaluation anchors")

    return {
        "valid": not errors,
        "benchmark_cases": len(rows),
        "independent_projects": len(projects),
        "language_counts": {
            language: sum(row.get("language") == language for row in rows)
            for language in ("fa", "en")
        },
        "new_technology_count": len({str(row.get("technology", "")) for row in rows}),
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate LionAI's independent requirements benchmark.")
    parser.add_argument("--benchmark", default="evaluation/requirements_benchmark.jsonl")
    parser.add_argument("--seeds", default="datasets/requirements_seed/curated_project_seeds.jsonl")
    args = parser.parse_args()
    report = validate_benchmark(args.benchmark, args.seeds)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
