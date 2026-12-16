"""Validate generated instruction JSONL files and detect split leakage."""
from __future__ import annotations

import gzip
import json
from collections import Counter
from pathlib import Path
from typing import Any

from lionai.data.repository_corpus import SPLITS, normalise_repository_path


def validate_instruction_corpus(input_dir: str | Path) -> dict[str, Any]:
    root = Path(input_dir)
    report: dict[str, Any] = {
        "input_dir": str(root.resolve()),
        "splits": {},
        "errors": [],
        "leakage_groups": {},
        "valid": True,
    }
    groups_by_split: dict[str, set[str]] = {split: set() for split in SPLITS}
    project_ids_by_split: dict[str, set[str]] = {split: set() for split in SPLITS}

    for split in SPLITS:
        path = root / f"{split}.jsonl.gz"
        if not path.is_file():
            raise FileNotFoundError(f"Missing instruction split: {path}")
        counts: Counter[str] = Counter()
        prompt_languages: Counter[str] = Counter()
        categories: Counter[str] = Counter()
        entry_counts: list[int] = []
        target_bytes: list[int] = []
        errors: list[str] = []

        with gzip.open(path, "rt", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                counts["examples"] += 1
                try:
                    record = json.loads(line)
                    prompt = record["prompt"]
                    target_raw = record["target"]
                    metadata = record["metadata"]
                    if not isinstance(prompt, str) or not prompt.strip():
                        raise ValueError("prompt must be a non-empty string")
                    if not isinstance(metadata, dict):
                        raise ValueError("metadata must be an object")
                    language = metadata.get("prompt_language")
                    if language not in ("fa", "en"):
                        raise ValueError(f"unsupported prompt_language: {language!r}")
                    target = json.loads(target_raw)
                    if not isinstance(target, dict):
                        raise ValueError("target must decode to an object")
                    if set(target) != {"project_name", "summary", "files"}:
                        raise ValueError("target keys must be project_name, summary, files")
                    if not isinstance(target["project_name"], str) or not target["project_name"].strip():
                        raise ValueError("project_name must be a non-empty string")
                    if not isinstance(target["summary"], str) or not target["summary"].strip():
                        raise ValueError("summary must be a non-empty string")
                    files = target["files"]
                    if not isinstance(files, list) or not files:
                        raise ValueError("files must be a non-empty list")

                    seen_paths: set[str] = set()
                    for entry in files:
                        if not isinstance(entry, dict) or set(entry) != {"path", "kind"}:
                            raise ValueError("each files entry must contain only path and kind")
                        normalized, problem = normalise_repository_path(str(entry["path"]))
                        if problem or normalized != entry["path"]:
                            raise ValueError(f"unsafe or non-normalized path: {entry['path']!r}")
                        if entry["kind"] not in ("file", "directory"):
                            raise ValueError(f"invalid entry kind: {entry['kind']!r}")
                        if normalized in seen_paths:
                            raise ValueError(f"duplicate target path: {normalized}")
                        seen_paths.add(normalized)

                    group_id = str(metadata.get("source_group_id", "")).strip()
                    project_id = str(metadata.get("source_project_id", "")).strip()
                    if not group_id or not project_id:
                        raise ValueError("source group/project identity missing for leakage audit")
                    groups_by_split[split].add(group_id)
                    project_ids_by_split[split].add(project_id)
                    prompt_languages[language] += 1
                    category = str(metadata.get("category_signal", "unknown"))
                    categories[category] += 1
                    entry_counts.append(len(files))
                    target_bytes.append(len(target_raw.encode("utf-8")))
                except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                    counts["invalid_examples"] += 1
                    if len(errors) < 25:
                        errors.append(f"line {line_number}: {exc}")

        counts["valid_examples"] = counts["examples"] - counts["invalid_examples"]
        report["splits"][split] = {
            "counts": dict(counts),
            "prompt_languages": dict(sorted(prompt_languages.items())),
            "categories": dict(sorted(categories.items())),
            "entry_count_min": min(entry_counts) if entry_counts else 0,
            "entry_count_max": max(entry_counts) if entry_counts else 0,
            "entry_count_mean": round(sum(entry_counts) / len(entry_counts), 2) if entry_counts else 0,
            "target_bytes_max": max(target_bytes) if target_bytes else 0,
            "errors": errors,
        }
        if counts["invalid_examples"]:
            report["valid"] = False
            report["errors"].append(f"{split}: {counts['invalid_examples']} invalid examples")

    for index, left in enumerate(SPLITS):
        for right in SPLITS[index + 1:]:
            overlap = sorted(groups_by_split[left] & groups_by_split[right])
            project_overlap = sorted(project_ids_by_split[left] & project_ids_by_split[right])
            if overlap or project_overlap:
                report["valid"] = False
                report["leakage_groups"][f"{left}__{right}"] = {
                    "group_overlap_count": len(overlap),
                    "project_overlap_count": len(project_overlap),
                    "sample_groups": overlap[:10],
                    "sample_projects": project_overlap[:10],
                }

    report["unique_source_groups"] = {
        split: len(values) for split, values in groups_by_split.items()
    }
    report["unique_source_projects"] = {
        split: len(values) for split, values in project_ids_by_split.items()
    }
    report["leakage_free"] = not report["leakage_groups"]
    return report
