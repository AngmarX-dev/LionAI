"""Convert the cleaned GitHub repository-tree CSV into bounded JSONL records.

The CSV is processed one repository snapshot at a time. Repository snapshots with
the same project_name share source_group so they cannot leak across data splits.
This script prepares data only; it does not start model training.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = Path(
    r"C:\Users\ehsan\Downloads\raw_data_per_repository"
    r"\lionai_training_dataset_clean.csv"
)
DEFAULT_OUTPUT = ROOT / "lionai" / "data" / "repository_corpus"
CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")


def stable_id(value: str, length: int = 24) -> str:
    return hashlib.sha256(value.encode("utf-8", errors="replace")).hexdigest()[:length]


def normalize_path(raw: str) -> str | None:
    if not isinstance(raw, str):
        return None
    value = raw.strip().replace("\\", "/")
    if not value or CONTROL_RE.search(value):
        return None
    while value.startswith("./"):
        value = value[2:]
    if value.startswith("/") or re.match(r"^[A-Za-z]:", value):
        return None
    parts = value.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        return None
    return value


def split_for_repository(project_name: str, train: float, validation: float) -> str:
    # Same repository name across 2016/2021/2026 always receives the same split.
    digest = hashlib.sha256(project_name.casefold().encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], "big") / 2**64
    if bucket < train:
        return "train"
    if bucket < train + validation:
        return "validation"
    return "holdout"


def write_project(
    writer: Any,
    project_id: str,
    year: str,
    project_name: str,
    entries: dict[str, str],
    chunk_entries: int,
    counters: Counter[str],
) -> None:
    ordered = sorted(entries.items(), key=lambda item: (item[0].casefold(), item[0]))
    source_group = "repository:" + project_name.casefold()
    total_chunks = (len(ordered) + chunk_entries - 1) // chunk_entries

    for chunk_index in range(total_chunks):
        chunk = ordered[chunk_index * chunk_entries:(chunk_index + 1) * chunk_entries]
        lines = [
            "<|project|>",
            f"Project: {project_name}",
            f"Snapshot: {year}",
            f"Chunk: {chunk_index + 1}/{total_chunks}",
            "Repository entries:",
        ]
        for path, kind in chunk:
            label = "DIRECTORY" if kind == "directory" else "FILE"
            lines.append(f"{label}\t{path}")

        record = {
            "id": "repo-tree-" + stable_id(f"{project_id}\0{chunk_index}"),
            "kind": "pretraining",
            "domain": "repository-structure",
            "language": "repository-tree",
            "source": "zenodo-github-repository-tree-dataset",
            "source_repository": project_name,
            "source_group": source_group,
            "text": "\n".join(lines),
            "metadata": {
                "project_id": project_id,
                "snapshot_year": year,
                "chunk_index": chunk_index,
                "chunk_count": total_chunks,
                "entry_count": len(chunk),
                "repository_entry_count": len(ordered),
            },
        }
        writer.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        counters["records_written"] += 1
        counters["entries_written"] += len(chunk)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--chunk-entries", type=int, default=128)
    parser.add_argument("--train", type=float, default=0.80)
    parser.add_argument("--validation", type=float, default=0.10)
    parser.add_argument("--max-projects", type=int, default=0,
                        help="Optional smoke-test limit; 0 means all projects.")
    args = parser.parse_args()

    if args.chunk_entries < 8:
        parser.error("--chunk-entries must be at least 8")
    if not (0 < args.train < 1 and 0 < args.validation < 1
            and args.train + args.validation < 1):
        parser.error("train/validation ratios must be positive and sum to less than 1")
    if not args.input.is_file():
        parser.error(f"CSV not found: {args.input}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "repository_trees.jsonl"
    report_path = args.output_dir / "repository_trees_report.json"
    counters: Counter[str] = Counter()
    split_projects: Counter[str] = Counter()
    split_entries: Counter[str] = Counter()
    seen_closed: set[str] = set()
    previous_id: str | None = None
    current: dict[str, Any] | None = None

    def flush(writer: Any) -> None:
        nonlocal current
        if current is None:
            return
        name = current["project_name"]
        split = split_for_repository(name, args.train, args.validation)
        write_project(
            writer,
            current["project_id"],
            current["year"],
            name,
            current["entries"],
            args.chunk_entries,
            counters,
        )
        split_projects[split] += 1
        split_entries[split] += len(current["entries"])
        counters["projects_written"] += 1
        current = None

    with args.input.open("r", encoding="utf-8-sig", newline="") as source, \
            output_path.open("w", encoding="utf-8", newline="") as target:
        reader = csv.DictReader(source)
        required = {"project_id", "year", "project_name", "path", "kind"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"CSV missing required columns: {sorted(missing)}")

        for row_number, row in enumerate(reader, start=2):
            project_id = (row.get("project_id") or "").strip()
            project_name = (row.get("project_name") or "").strip()
            year = (row.get("year") or "").strip()
            if not project_id or not project_name or not year:
                counters["invalid_metadata_rows"] += 1
                continue

            if project_id != previous_id:
                if project_id in seen_closed:
                    raise ValueError(
                        f"CSV is not grouped by project_id; project reappeared at row {row_number}: {project_id}"
                    )
                flush(target)
                if previous_id is not None:
                    seen_closed.add(previous_id)
                current = {
                    "project_id": project_id,
                    "project_name": project_name,
                    "year": year,
                    "entries": {},
                }
                previous_id = project_id

                if args.max_projects and counters["projects_written"] >= args.max_projects:
                    break

            path = normalize_path(row.get("path") or "")
            kind = (row.get("kind") or "").strip().casefold()
            if path is None or kind not in {"file", "directory"}:
                counters["invalid_entries"] += 1
                continue

            existing = current["entries"].get(path)
            if existing is None:
                current["entries"][path] = kind
            elif existing != kind:
                # A path with descendants must be a directory; prefer directory
                # on conflicting duplicate metadata and record the conflict.
                current["entries"][path] = (
                    "directory" if "directory" in {existing, kind} else existing
                )
                counters["kind_conflicts"] += 1
            else:
                counters["duplicate_entries"] += 1

            counters["rows_read"] += 1
            if counters["rows_read"] % 1_000_000 == 0:
                print(
                    f"Rows: {counters['rows_read']:,} | "
                    f"projects written: {counters['projects_written']:,}",
                    flush=True,
                )

        flush(target)

    report = {
        "format_version": 1,
        "input": str(args.input),
        "output": str(output_path),
        "chunk_entries": args.chunk_entries,
        "split_ratios": {
            "train": args.train,
            "validation": args.validation,
            "holdout": 1 - args.train - args.validation,
        },
        "split_assignment": "stable SHA-256 of casefolded project_name; snapshots stay together",
        "split_project_counts": dict(split_projects),
        "split_entry_counts": dict(split_entries),
        "counts": dict(counters),
        "warnings": [
            "This output is a preparation corpus, not yet a tokenized training shard.",
            "Do not run the legacy train_scratch.py on this corpus; its current loader materializes all records/windows in RAM.",
            "Next step is streaming tokenization and mmap-backed training batches.",
        ],
    }
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
