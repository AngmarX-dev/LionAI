"""Deterministic split manifest with source- and prompt-level leakage prevention."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from lionai.dataset_audit import instruction_subject, normalize_text

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "lionai" / "data" / "scratch"
DEFAULT_OUTPUT = DATA_DIR / "split_manifest.json"


def discover_files(data_dir: Path = DATA_DIR) -> list[Path]:
    return sorted(
        path for path in data_dir.glob("*.jsonl")
        if path.name.startswith(("instruction_batch_", "pretraining_batch_"))
        or path.name == "repository_trees.jsonl"
    )


def assign_split(group_key: str, train: float, validation: float) -> str:
    value = int.from_bytes(hashlib.sha256(group_key.encode("utf-8")).digest()[:8], "big")
    bucket = value / 2**64
    if bucket < train:
        return "train"
    if bucket < train + validation:
        return "validation"
    return "holdout"


def _stable_group_id(keys: set[str]) -> str:
    payload = "\n".join(sorted(keys))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def build_manifest(
    files: list[Path] | None = None,
    train: float = 0.8,
    validation: float = 0.1,
) -> dict[str, Any]:
    if not 0 < train < 1 or not 0 < validation < 1 or train + validation >= 1:
        raise ValueError("train and validation must be positive and sum to less than 1")

    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    errors: list[str] = []
    for path in files if files is not None else discover_files():
        kind = "instruction" if path.name.startswith("instruction_") else "pretraining"
        # Iterate line-by-line: repository corpora can be several gigabytes.
        with path.open("r", encoding="utf-8") as source:
            for line_no, line in enumerate(source, 1):
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as exc:
                    errors.append(f"{path}:{line_no}: invalid JSON ({exc.msg})")
                    continue
                if not isinstance(item, dict):
                    errors.append(f"{path}:{line_no}: record must be an object")
                    continue
    
                record_id = item.get("id")
                domain = item.get("domain")
                text_field = "input" if kind == "instruction" else "text"
                text_value = item.get(text_field)
                if not isinstance(record_id, str) or not record_id:
                    errors.append(f"{path}:{line_no}: missing id")
                    continue
                if record_id in seen:
                    errors.append(f"{path}:{line_no}: duplicate id {record_id}")
                    continue
                if not isinstance(domain, str) or not domain:
                    errors.append(f"{path}:{line_no}: missing domain")
                    continue
                if not isinstance(text_value, str) or not text_value.strip():
                    errors.append(f"{path}:{line_no}: missing {text_field}")
                    continue
                seen.add(record_id)
    
                language = item.get("language") or "unspecified"
                source_group = item.get("source_group")
                if isinstance(source_group, str) and source_group.strip():
                    source_key = f"{kind}\0source\0{source_group.casefold()}"
                else:
                    source_key = f"{kind}\0{language}\0{domain.casefold()}"
    
                # Identical task descriptions must remain in one split even when they
                # originate from different repositories (e.g. adjacent upstream versions).
                if kind == "instruction":
                    subject = instruction_subject(text_value)
                else:
                    subject = normalize_text(text_value)
                prompt_key = f"{kind}\0prompt\0{subject}" if subject else source_key
    
                rows.append({
                    "id": record_id,
                    "kind": kind,
                    "language": language,
                    "domain": domain,
                    "source_file": path.name,
                    "_group_keys": {source_key, prompt_key},
                })
    
    if errors:
        raise ValueError("\n".join(errors))

    # Connected components merge records sharing either a source group or a prompt.
    parents = list(range(len(rows)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(left: int, right: int) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parents[root_right] = root_left

    first_for_key: dict[str, int] = {}
    for index, row in enumerate(rows):
        for key in row["_group_keys"]:
            previous = first_for_key.setdefault(key, index)
            union(index, previous)

    component_keys: dict[int, set[str]] = {}
    for index, row in enumerate(rows):
        root = find(index)
        component_keys.setdefault(root, set()).update(row["_group_keys"])

    for index, row in enumerate(rows):
        group = _stable_group_id(component_keys[find(index)])
        row["group"] = group
        row["split"] = assign_split(group, train, validation)
        del row["_group_keys"]

    counts = Counter(row["split"] for row in rows)
    group_splits: dict[str, set[str]] = {}
    for row in rows:
        group_splits.setdefault(row["group"], set()).add(row["split"])
    leakage = [group for group, splits in group_splits.items() if len(splits) > 1]
    if leakage:
        raise AssertionError(f"group leakage detected: {leakage[:5]}")

    return {
        "format_version": 3,
        "algorithm": "sha256_connected_source_and_prompt_groups",
        "ratios": {"train": train, "validation": validation, "holdout": 1 - train - validation},
        "records": len(rows),
        "split_counts": dict(sorted(counts.items())),
        "group_count": len(group_splits),
        "evaluation_file_included": False,
        "records_manifest": rows,
        "notes": [
            "Instruction/pretraining batch files and repository_trees.jsonl are read; JSONL inputs are streamed line-by-line.",
            "evaluation_*.jsonl files are intentionally excluded.",
            "Records sharing a source_group or normalized instruction description are assigned together.",
            "Pretraining records without source_group are grouped by kind/language/domain and exact normalized text.",
            "Hash assignment is deterministic; actual ratios vary with the number and size of connected groups.",
            "This is a manifest, not tokenization or model training.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a deterministic LionAI data split manifest.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--train", type=float, default=0.8)
    parser.add_argument("--validation", type=float, default=0.1)
    parser.add_argument(
        "--files", nargs="+", type=Path,
        help="Explicit JSONL input files. Omit to discover all instruction/pretraining batches.",
    )
    args = parser.parse_args()
    selected_files = None
    if args.files:
        selected_files = [
            path if path.is_absolute() else ROOT / path
            for path in args.files
        ]
        missing = [str(path) for path in selected_files if not path.is_file()]
        if missing:
            parser.error("input file(s) not found: " + ", ".join(missing))
    manifest = build_manifest(files=selected_files, train=args.train, validation=args.validation)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: manifest[key] for key in (
        "records", "split_counts", "group_count", "evaluation_file_included"
    )}, indent=2))
    print(f"Manifest written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
