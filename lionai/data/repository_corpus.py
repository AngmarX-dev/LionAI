"""Build leakage-aware, compressed repository-tree splits from the source CSV."""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, TextIO

REQUIRED_COLUMNS = ("project_id", "year", "project_name", "path", "kind")
SPLITS = ("train", "validation", "holdout")


def normalise_group_name(name: str) -> str:
    """Conservative grouping key for snapshots with the same project name."""
    return " ".join(name.casefold().split())


def split_for_group(group_name: str) -> str:
    """Stable 90/5/5 split assignment based on the normalised group name."""
    digest = hashlib.sha256(group_name.encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], "big") % 100
    if bucket < 90:
        return "train"
    if bucket < 95:
        return "validation"
    return "holdout"


def normalise_repository_path(raw_path: str) -> tuple[str | None, str | None]:
    """Normalize separators; reject unsafe or structurally ambiguous paths."""
    value = raw_path.strip()
    if not value:
        return None, "empty"
    if "\x00" in value:
        return None, "nul_byte"
    value = value.replace("\\", "/")
    if value.startswith("/") or re.match(r"^[A-Za-z]:", value):
        return None, "absolute_path"
    parts = value.split("/")
    if any(part in ("", ".", "..") for part in parts):
        return None, "invalid_segment"
    return "/".join(parts), None


def _write_record(handle: TextIO, record: dict[str, Any]) -> None:
    handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
    handle.write("\n")


def prepare_repository_corpus(
    csv_path: str | Path,
    output_dir: str | Path,
    *,
    max_snapshots: int | None = None,
) -> dict[str, Any]:
    """Stream snapshots into gzip JSONL files with deterministic group splits.

    Only one repository snapshot's entries are held in memory at a time.
    Output files are written to temporary paths and atomically published only
    after the entire selected input has been processed successfully.
    """
    source = Path(csv_path)
    destination = Path(output_dir)
    if not source.is_file():
        raise FileNotFoundError(f"Dataset CSV does not exist: {source}")
    if max_snapshots is not None and max_snapshots < 1:
        raise ValueError("max_snapshots must be >= 1 when provided")

    destination.mkdir(parents=True, exist_ok=True)
    temporary_paths = {
        split: destination / f".{split}.jsonl.gz.tmp" for split in SPLITS
    }
    final_paths = {
        split: destination / f"{split}.jsonl.gz" for split in SPLITS
    }

    rows = 0
    snapshots = 0
    entries_total = 0
    split_snapshots: Counter[str] = Counter()
    split_entries: Counter[str] = Counter()
    years: Counter[str] = Counter()
    kinds: Counter[str] = Counter()
    rejected_paths: Counter[str] = Counter()
    normalized_backslashes = 0
    duplicate_paths = 0
    unknown_kinds: Counter[str] = Counter()
    seen_project_ids: set[str] = set()
    closed_project_ids: set[str] = set()
    current_id: str | None = None
    current_record: dict[str, Any] | None = None
    current_entries: list[dict[str, str]] = []
    current_path_set: set[str] = set()
    handles: dict[str, TextIO] = {}
    published = False
    truncated = False

    def flush_current() -> None:
        nonlocal snapshots, entries_total, current_record, current_entries
        nonlocal current_path_set
        if current_record is None:
            return
        split = split_for_group(current_record["group_id"])
        current_record["entries"] = sorted(
            current_entries, key=lambda item: (item["path"], item["kind"])
        )
        _write_record(handles[split], current_record)
        snapshots += 1
        count = len(current_entries)
        entries_total += count
        split_snapshots[split] += 1
        split_entries[split] += count
        current_entries = []
        current_path_set = set()
        current_record = None

    try:
        for split, path in temporary_paths.items():
            handles[split] = gzip.open(
                path, "wt", encoding="utf-8", newline="\n", compresslevel=6
            )

        with source.open("r", encoding="utf-8-sig", newline="") as source_handle:
            reader = csv.DictReader(source_handle)
            columns = reader.fieldnames or []
            missing = [column for column in REQUIRED_COLUMNS if column not in columns]
            if missing:
                raise ValueError("CSV missing columns: " + ", ".join(missing))

            for row_number, row in enumerate(reader, start=2):
                project_id = (row.get("project_id") or "").strip()
                if current_id is not None and project_id != current_id:
                    flush_current()
                    if max_snapshots is not None and snapshots >= max_snapshots:
                        truncated = True
                        break

                rows += 1
                year = (row.get("year") or "").strip()
                project_name = (row.get("project_name") or "").strip()
                raw_path = (row.get("path") or "").strip()
                kind = (row.get("kind") or "").strip().casefold()

                if not all((project_id, year, project_name, raw_path, kind)):
                    raise ValueError(f"Empty required field at CSV row {row_number}")

                if project_id != current_id:
                    if project_id in closed_project_ids:
                        raise ValueError(
                            f"Non-contiguous project_id {project_id!r} at row {row_number}"
                        )
                    if current_id is not None:
                        closed_project_ids.add(current_id)
                    if project_id in seen_project_ids:
                        raise ValueError(f"Duplicate project snapshot id: {project_id}")
                    seen_project_ids.add(project_id)
                    current_id = project_id
                    group_id = normalise_group_name(project_name)
                    current_record = {
                        "project_id": project_id,
                        "project_name": project_name,
                        "year": year,
                        "group_id": group_id,
                    }

                normalized_path, problem = normalise_repository_path(raw_path)
                if problem:
                    rejected_paths[problem] += 1
                    continue
                if "\\" in raw_path:
                    normalized_backslashes += 1
                if kind not in ("file", "directory"):
                    unknown_kinds[kind] += 1
                    continue
                if normalized_path in current_path_set:
                    duplicate_paths += 1
                    continue

                current_path_set.add(normalized_path)
                current_entries.append({"path": normalized_path, "kind": kind})
                years[year] += 1
                kinds[kind] += 1

        flush_current()
        for handle in handles.values():
            handle.close()
        handles.clear()

        for split in SPLITS:
            os.replace(temporary_paths[split], final_paths[split])
        published = True
    finally:
        for handle in handles.values():
            handle.close()
        if not published:
            for path in temporary_paths.values():
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass

    return {
        "source": str(source.resolve()),
        "output_dir": str(destination.resolve()),
        "complete_dataset": not truncated,
        "max_snapshots": max_snapshots,
        "rows_read": rows,
        "snapshots_written": snapshots,
        "entries_written": entries_total,
        "split_snapshots": dict(sorted(split_snapshots.items())),
        "split_entries": dict(sorted(split_entries.items())),
        "entry_years": dict(sorted(years.items())),
        "entry_kinds": dict(sorted(kinds.items())),
        "rejected_paths": dict(sorted(rejected_paths.items())),
        "normalized_backslash_paths": normalized_backslashes,
        "duplicate_paths_skipped": duplicate_paths,
        "unknown_kinds_skipped": dict(sorted(unknown_kinds.items())),
        "grouping": "normalized project_name; conservative approximation, not canonical repository identity",
        "split_policy": {"train": "90%", "validation": "5%", "holdout": "5%"},
        "outputs": {split: str(final_paths[split].resolve()) for split in SPLITS},
        "memory_strategy": "one snapshot and its unique paths at a time; compressed JSONL",
    }
