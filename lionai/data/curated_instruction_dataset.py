"""Build a curated, requirements-grounded bilingual instruction dataset."""
from __future__ import annotations

import gzip
import json
import hashlib
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Any

from lionai.data.repository_corpus import SPLITS, normalise_repository_path

TECHNOLOGY_LANGUAGES = {
    "Flask": "Python",
    "FastAPI": "Python",
    "Django": "Python",
    "Next.js": "TypeScript",
    "React Vite TypeScript": "TypeScript",
    "Express TypeScript": "TypeScript",
    "Flutter Dart": "Dart",
    "Go": "Go",
    "Rust": "Rust",
    "Unity C#": "C#",
    "Spring Boot Java": "Java",
    "Laravel PHP": "PHP",
    "C++ Qt": "C++",
    "Python": "Python",
    "Android Kotlin Compose": "Kotlin",
    "Vue 3 TypeScript": "TypeScript",
    "SvelteKit TypeScript": "TypeScript",
    "Electron TypeScript": "TypeScript",
    "ASP.NET Core C#": "C#",
    "Ruby on Rails": "Ruby",
    "Swift SwiftUI": "Swift",
    "Terraform HCL": "HCL",
    "Symfony PHP": "PHP",
    "Python Apache Airflow": "Python",
}


def _build_tree(seed: dict[str, Any]) -> list[dict[str, str]]:
    raw_paths = seed.get("paths")
    if not isinstance(raw_paths, list) or not raw_paths:
        raise ValueError(f"{seed.get('id')}: paths must be a non-empty list")
    kinds: dict[str, str] = {}
    for raw in raw_paths:
        if not isinstance(raw, str):
            raise ValueError(f"{seed.get('id')}: path must be a string")
        normalized, problem = normalise_repository_path(raw)
        if problem or normalized != raw:
            raise ValueError(f"{seed.get('id')}: unsafe/non-normalized path {raw!r}")
        kind = "file" if PurePosixPath(raw).suffix else "directory"
        if raw in kinds and kinds[raw] != kind:
            raise ValueError(f"{seed.get('id')}: conflicting path kind {raw}")
        kinds[raw] = kind
        for parent in PurePosixPath(raw).parents:
            parent_text = parent.as_posix()
            if parent_text == ".":
                continue
            if kinds.get(parent_text) == "file":
                raise ValueError(f"{seed.get('id')}: file used as parent: {parent_text}")
            kinds.setdefault(parent_text, "directory")

    for path, kind in list(kinds.items()):
        if kind == "file" and any(other.startswith(path + "/") for other in kinds):
            raise ValueError(f"{seed.get('id')}: file has descendants: {path}")

    return [{"path": path, "kind": kinds[path]} for path in sorted(kinds)]


def build_curated_dataset(seed_file: str | Path, output_dir: str | Path) -> dict[str, Any]:
    source = Path(seed_file)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    records_by_split: dict[str, list[dict[str, Any]]] = {split: [] for split in SPLITS}
    seen_ids: set[str] = set()
    counts: Counter[str] = Counter()
    category_counts: Counter[str] = Counter()
    language_counts: Counter[str] = Counter()
    project_category_counts: Counter[str] = Counter()
    project_language_counts: Counter[str] = Counter()
    technology_counts: Counter[str] = Counter()
    tree_owners: dict[str, list[str]] = defaultdict(list)

    with source.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            seed = json.loads(line)
            seed_id = str(seed.get("id", "")).strip()
            split = seed.get("split")
            if not seed_id or seed_id in seen_ids:
                raise ValueError(f"line {line_no}: missing or duplicate seed id {seed_id!r}")
            if split not in records_by_split:
                raise ValueError(f"line {line_no}: invalid split {split!r}")
            seen_ids.add(seed_id)

            prompt_sets = {"fa": seed.get("fa"), "en": seed.get("en")}
            if any(not isinstance(values, list) or not values for values in prompt_sets.values()):
                raise ValueError(f"{seed_id}: both fa and en prompt lists are required")
            technology = str(seed.get("technology", "unknown"))
            primary_language = str(seed.get("primary_language") or TECHNOLOGY_LANGUAGES.get(technology, "unknown"))
            tree = _build_tree(seed)
            category = str(seed.get("category", "unknown"))
            project_category_counts[category] += 1
            project_language_counts[primary_language] += 1
            technology_counts[technology] += 1
            tree_fingerprint = hashlib.sha256(json.dumps(tree, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()
            tree_owners[tree_fingerprint].append(seed_id)
            target = {
                "project_name": seed["name"],
                "summary": seed["summary"],
                "files": tree,
            }
            target_raw = json.dumps(target, ensure_ascii=False, separators=(",", ":"))
            for language, prompts in prompt_sets.items():
                for variant, prompt in enumerate(prompts):
                    if not isinstance(prompt, str) or not prompt.strip():
                        raise ValueError(f"{seed_id}: empty prompt")
                    records_by_split[split].append({
                        "prompt": prompt.strip(),
                        "target": target_raw,
                        "metadata": {
                            "prompt_language": language,
                            "primary_language": primary_language,
                            "framework_signal": technology,
                            "category_signal": seed["category"],
                            "source_year": "curated",
                            "source_project_id": f"curated:{seed_id}",
                            "source_group_id": f"curated:{seed_id}",
                            "source_entry_count": len(tree),
                            "supervision": "curated-requirements",
                            "prompt_variant": variant,
                        },
                    })
                    counts[split] += 1
                    category_counts[category] += 1
                    language_counts[primary_language] += 1

    missing = [split for split, rows in records_by_split.items() if not rows]
    if missing:
        raise ValueError(f"curated dataset has empty splits: {missing}")

    for split, rows in records_by_split.items():
        path = destination / f"{split}.jsonl.gz"
        temporary = path.with_suffix(path.suffix + ".tmp")
        with gzip.open(temporary, "wt", encoding="utf-8", newline="\n", compresslevel=6) as out:
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        temporary.replace(path)

    seeds = _read_seeds(source)
    report = {
        "schema_version": 1,
        "method": "curated_requirements_to_project_tree",
        "seed_file": str(source),
        "seed_projects": len(seen_ids),
        "examples_per_split": dict(counts),
        "example_counts_by_category": dict(sorted(category_counts.items())),
        "project_counts_by_category": dict(sorted(project_category_counts.items())),
        "example_counts_by_primary_language": dict(sorted(language_counts.items())),
        "project_counts_by_primary_language": dict(sorted(project_language_counts.items())),
        "project_counts_by_technology": dict(sorted(technology_counts.items())),
        "unique_tree_fingerprints": len(tree_owners),
        "duplicate_tree_groups": [sorted(ids) for ids in tree_owners.values() if len(ids) > 1],
        "prompt_languages": {
            "fa": sum(len(s.get("fa", [])) for s in seeds),
            "en": sum(len(s.get("en", [])) for s in seeds),
        },
        "limitations": [
            "This is a curated seed set and does not yet represent the full diversity of real software requirements.",
            "Multiple prompt paraphrases for one project remain in the same split.",
            "Project trees are curated templates and require expansion and human review.",
        ],
        "training_gate": "REQUIRES_HUMAN_REVIEW_AND_MERGED_DATASET_EVALUATION",
    }
    (destination / "curated-dataset-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def _read_seeds(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
