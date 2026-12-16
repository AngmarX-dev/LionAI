"""Prepare repository-tree snapshots directly from per-repository CSV files.

Expected layout:
    raw_root/<year>/<owner>_<repository>.csv

Each CSV is headerless and contains two columns: relative_path, kind.
Kinds accept f/d and file/directory. Source files are never modified.
"""
from __future__ import annotations

import csv
import gzip
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

from lionai.data.repository_corpus import (
    SPLITS,
    normalise_group_name,
    normalise_repository_path,
    split_for_group,
)


KIND_MAP = {
    "f": "file",
    "file": "file",
    "d": "directory",
    "dir": "directory",
    "directory": "directory",
}


def _write(handle: Any, record: dict[str, Any]) -> None:
    handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def prepare_raw_repository_corpus(
    raw_root: str | Path,
    output_dir: str | Path,
    *,
    min_entries: int = 1,
    max_entries: int | None = None,
) -> dict[str, Any]:
    """Convert year/repository CSVs to leakage-aware gzip JSONL splits.

    Repository identity is the normalized CSV filename stem. Snapshots with
    the same stem in different year folders are always assigned to one split.
    Only one repository CSV is held in memory at a time.
    """
    source = Path(raw_root)
    destination = Path(output_dir)
    if not source.is_dir():
        raise FileNotFoundError(f"Raw repository directory not found: {source}")
    if min_entries < 1:
        raise ValueError("min_entries must be >= 1")
    if max_entries is not None and max_entries < min_entries:
        raise ValueError("max_entries must be >= min_entries")

    csv_files = sorted(p for p in source.glob("*/*.csv") if p.is_file())
    if not csv_files:
        raise ValueError(f"No year/repository CSV files found under: {source}")

    destination.mkdir(parents=True, exist_ok=True)
    temporary = {s: destination / f".{s}.jsonl.gz.tmp" for s in SPLITS}
    final = {s: destination / f"{s}.jsonl.gz" for s in SPLITS}
    handles: dict[str, Any] = {}
    report: dict[str, Any] = {
        "source_dir": str(source.resolve()),
        "output_dir": str(destination.resolve()),
        "method": "per_repository_csv_path_kind_conversion",
        "identity": "normalized CSV filename stem; same stem across years stays in one split",
        "split_policy": {"train": "90%", "validation": "5%", "holdout": "5%"},
        "source_csv_files": len(csv_files),
        "source_bytes": sum(p.stat().st_size for p in csv_files),
        "snapshots_written": 0,
        "entries_written": 0,
        "split_snapshots": Counter(),
        "split_entries": Counter(),
        "years": Counter(),
        "kinds": Counter(),
        "skipped": Counter(),
        "rejected_paths": Counter(),
        "duplicate_paths": 0,
        "unknown_kinds": Counter(),
        "outputs": {},
    }

    published = False
    try:
        for split in SPLITS:
            handles[split] = gzip.open(
                temporary[split], "wt", encoding="utf-8", newline="\n", compresslevel=6
            )

        seen_snapshot_ids: set[str] = set()
        for csv_path in csv_files:
            year = csv_path.parent.name.strip()
            if not year.isdigit() or len(year) != 4:
                report["skipped"]["invalid_year_folder"] += 1
                continue

            project_name = csv_path.stem.strip()
            group_id = normalise_group_name(project_name)
            if not group_id:
                report["skipped"]["empty_repository_name"] += 1
                continue

            project_id = f"{year}:{csv_path.name.casefold()}"
            if project_id in seen_snapshot_ids:
                raise ValueError(f"Duplicate snapshot identity: {project_id}")
            seen_snapshot_ids.add(project_id)

            entries: list[dict[str, str]] = []
            seen_paths: set[str] = set()
            with csv_path.open("r", encoding="utf-8-sig", newline="") as src:
                reader = csv.reader(src)
                for row_number, row in enumerate(reader, start=1):
                    if not row or all(not cell.strip() for cell in row):
                        report["skipped"]["blank_rows"] += 1
                        continue
                    if row_number == 1 and len(row) >= 2 and row[0].strip().casefold() in {
                        "path", "file", "filename", "relative_path"
                    }:
                        continue
                    if len(row) != 2:
                        raise ValueError(
                            f"{csv_path}:{row_number}: expected 2 CSV columns, got {len(row)}"
                        )

                    path_value, problem = normalise_repository_path(row[0])
                    if problem:
                        report["rejected_paths"][problem] += 1
                        continue
                    kind_key = row[1].strip().casefold()
                    kind = KIND_MAP.get(kind_key)
                    if kind is None:
                        report["unknown_kinds"][kind_key or "[empty]"] += 1
                        continue
                    if path_value in seen_paths:
                        report["duplicate_paths"] += 1
                        continue
                    seen_paths.add(path_value)
                    entries.append({"path": path_value, "kind": kind})

            if len(entries) < min_entries:
                report["skipped"]["too_few_entries"] += 1
                continue
            if max_entries is not None and len(entries) > max_entries:
                report["skipped"]["too_many_entries"] += 1
                continue

            entries.sort(key=lambda item: (item["path"], item["kind"]))
            split = split_for_group(group_id)
            _write(handles[split], {
                "project_id": project_id,
                "project_name": project_name,
                "year": year,
                "group_id": group_id,
                "entries": entries,
            })
            report["snapshots_written"] += 1
            report["entries_written"] += len(entries)
            report["split_snapshots"][split] += 1
            report["split_entries"][split] += len(entries)
            report["years"][year] += 1
            report["kinds"].update(entry["kind"] for entry in entries)

        for handle in handles.values():
            handle.close()
        handles.clear()
        for split in SPLITS:
            os.replace(temporary[split], final[split])
        published = True
    finally:
        for handle in handles.values():
            handle.close()
        if not published:
            for path in temporary.values():
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass

    for key in ("split_snapshots", "split_entries", "years", "kinds", "skipped",
                "rejected_paths", "unknown_kinds"):
        report[key] = dict(sorted(report[key].items()))
    report["outputs"] = {s: str(final[s].resolve()) for s in SPLITS}
    report["leakage_control"] = (
        "All year snapshots sharing the same normalized CSV filename stem "
        "are assigned to the same split."
    )
    report["source_policy"] = "Read-only; raw CSV files are not changed."
    return report
