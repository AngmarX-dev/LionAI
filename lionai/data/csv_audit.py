"""Streaming audit for the repository-tree CSV used by LionAI.

The audit deliberately keeps only small project-level counters in memory. It
never loads the multi-gigabyte CSV or all file paths into RAM.
"""
from __future__ import annotations

import csv
import json
import ntpath
import time
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any

REQUIRED_COLUMNS = ("project_id", "year", "project_name", "path", "kind")


def _normalise_name(value: str) -> str:
    return " ".join(value.casefold().split())


def _path_problem(value: str) -> str | None:
    if not value:
        return "empty"
    if "\x00" in value:
        return "nul_byte"
    if "\\" in value:
        return "backslash_separator"
    drive, _ = ntpath.splitdrive(value)
    if drive or value.startswith("/"):
        return "absolute_path"
    parts = PurePosixPath(value).parts
    if any(part == ".." for part in parts):
        return "parent_traversal"
    if any(part == "." for part in parts):
        return "dot_segment"
    return None


def audit_repository_csv(
    csv_path: str | Path,
    *,
    sample_limit: int = 5,
) -> dict[str, Any]:
    """Read a repository CSV sequentially and return a compact audit report."""
    source = Path(csv_path)
    if not source.is_file():
        raise FileNotFoundError(f"Dataset CSV does not exist: {source}")
    if sample_limit < 0:
        raise ValueError("sample_limit must be >= 0")

    started = time.perf_counter()
    years: Counter[str] = Counter()
    kinds: Counter[str] = Counter()
    missing: Counter[str] = Counter()
    path_problems: Counter[str] = Counter()
    project_ids: set[str] = set()
    repository_names: set[str] = set()
    samples: list[dict[str, str]] = []
    closed_project_ids: set[str] = set()
    current_project_id: str | None = None
    non_contiguous_project_blocks = 0
    rows = 0

    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        missing_columns = [name for name in REQUIRED_COLUMNS if name not in fieldnames]
        if missing_columns:
            raise ValueError(
                "CSV is missing required columns: " + ", ".join(missing_columns)
            )

        for row_number, row in enumerate(reader, start=2):
            rows += 1
            values = {
                key: (row.get(key) or "").strip()
                for key in REQUIRED_COLUMNS
            }

            for key, value in values.items():
                if not value:
                    missing[key] += 1

            project_id = values["project_id"]
            project_name = values["project_name"]
            year = values["year"]
            kind = values["kind"].casefold()
            path = values["path"]

            if project_id:
                project_ids.add(project_id)
                if project_id != current_project_id:
                    if current_project_id is not None:
                        closed_project_ids.add(current_project_id)
                    if project_id in closed_project_ids:
                        non_contiguous_project_blocks += 1
                    current_project_id = project_id

            if project_name:
                repository_names.add(_normalise_name(project_name))
            if year:
                years[year] += 1
            if kind:
                kinds[kind] += 1

            problem = _path_problem(path)
            if problem:
                path_problems[problem] += 1

            if len(samples) < sample_limit:
                samples.append(values)

    elapsed = time.perf_counter() - started
    return {
        "dataset": {
            "path": str(source.resolve()),
            "size_bytes": source.stat().st_size,
        },
        "schema": {
            "required_columns": list(REQUIRED_COLUMNS),
            "columns": fieldnames,
        },
        "counts": {
            "rows": rows,
            "project_snapshots": len(project_ids),
            "normalised_project_name_groups": len(repository_names),
            "years": dict(sorted(years.items())),
            "kinds": dict(sorted(kinds.items())),
        },
        "quality": {
            "missing_values_by_column": dict(sorted(missing.items())),
            "path_problems": dict(sorted(path_problems.items())),
            "non_contiguous_project_blocks": non_contiguous_project_blocks,
        },
        "samples": samples,
        "runtime_seconds": round(elapsed, 3),
        "memory_strategy": "streaming; project identifiers and aggregate counters only",
        "notes": [
            "Project-name grouping is an approximation because the CSV has no repository owner or canonical URL.",
            "A project snapshot is identified by project_id.",
            "This audit does not create training examples, splits, tokenizers, or model weights.",
        ],
    }


def write_json_atomic(data: dict[str, Any], destination: str | Path) -> Path:
    output = Path(destination)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(output)
    return output
