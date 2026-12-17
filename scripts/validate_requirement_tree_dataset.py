from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path, PurePosixPath


def validate_record(row: dict, line_number: int) -> list[str]:
    errors = []
    required = {"id", "family", "prompt", "target"}
    if set(row) != required:
        errors.append(f"line {line_number}: expected keys {sorted(required)}")
        return errors
    if not all(isinstance(row[k], str) and row[k].strip() for k in ("id", "family", "prompt")):
        errors.append(f"line {line_number}: id, family, and prompt must be non-empty strings")
    target = row["target"]
    if not isinstance(target, dict) or set(target) != {"project_name", "project_type", "paths"}:
        errors.append(f"line {line_number}: invalid target schema")
        return errors
    if not all(isinstance(target[k], str) and target[k].strip() for k in ("project_name", "project_type")):
        errors.append(f"line {line_number}: project_name and project_type must be non-empty strings")
    paths = target["paths"]
    if not isinstance(paths, list) or not paths:
        errors.append(f"line {line_number}: paths must be a non-empty list")
        return errors
    seen = set()
    for item in paths:
        if not isinstance(item, list) or len(item) != 2:
            errors.append(f"line {line_number}: each path must be [path, kind]")
            continue
        path, kind = item
        if not isinstance(path, str) or not path or "\\\\" in path:
            errors.append(f"line {line_number}: invalid path {path!r}")
            continue
        parsed = PurePosixPath(path)
        if parsed.is_absolute() or any(part in {"", ".", ".."} for part in path.split("/")):
            errors.append(f"line {line_number}: unsafe or non-normalized path {path!r}")
        if path in seen:
            errors.append(f"line {line_number}: duplicate path {path!r}")
        seen.add(path)
        if kind not in {"dir", "file"}:
            errors.append(f"line {line_number}: invalid kind for {path!r}")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate curated English requirement-to-project-tree examples.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if not args.input.is_file():
        raise SystemExit(f"Dataset not found: {args.input}")
    ids = set()
    families = Counter()
    errors = []
    count = 0
    with args.input.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                errors.append(f"line {line_number}: blank lines are not allowed")
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"line {line_number}: invalid JSON: {exc}")
                continue
            errors.extend(validate_record(row, line_number))
            if isinstance(row, dict):
                record_id = row.get("id")
                if record_id in ids:
                    errors.append(f"line {line_number}: duplicate id {record_id!r}")
                ids.add(record_id)
                if isinstance(row.get("family"), str):
                    families[row["family"]] += 1
            count += 1

    report = {
        "schema_version": 1,
        "dataset": args.input.name,
        "examples": count,
        "unique_families": len(families),
        "family_counts": dict(families.most_common()),
        "labeling": "curated_seed",
        "limitations": [
            "This is a small manually authored seed set, not a representative benchmark.",
            "Examples require review before being treated as production-quality supervision.",
            "Do not split near-duplicate prompts or snapshots across train and evaluation sets.",
            "No model training or GGUF export is performed by this validator."
        ],
        "valid": not errors,
        "errors": errors,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
