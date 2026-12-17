"""Deterministically combine curated requirement examples with weak path-derived examples."""
from __future__ import annotations

import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

SPLITS = ("train", "validation", "holdout")


def _read_rows(root: Path, split: str) -> list[dict[str, Any]]:
    path = root / f"{split}.jsonl.gz"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {split} split: {path}")
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}") from exc
            if not isinstance(row, dict) or not isinstance(row.get("prompt"), str) or not row["prompt"].strip():
                raise ValueError(f"Invalid prompt record at {path}:{line_no}")
            if not isinstance(row.get("target"), str) or not row["target"].strip():
                raise ValueError(f"Invalid target record at {path}:{line_no}")
            metadata = row.get("metadata")
            if not isinstance(metadata, dict):
                raise ValueError(f"Missing metadata at {path}:{line_no}")
            rows.append(row)
    return rows


def _group_id(row: dict[str, Any]) -> str:
    metadata = row["metadata"]
    return str(metadata.get("source_group_id") or metadata.get("source_project_id") or "")


def _stable_seed(seed: int, split: str, source: str) -> int:
    digest = hashlib.sha256(f"{seed}:{split}:{source}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def _deduplicate(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    seen: set[str] = set()
    result = []
    removed = 0
    for row in rows:
        key = hashlib.sha256((row["prompt"] + "\0" + row["target"]).encode("utf-8")).hexdigest()
        if key in seen:
            removed += 1
            continue
        seen.add(key)
        result.append(row)
    return result, removed


def build_mixed_dataset(
    curated_dir: str | Path,
    weak_dir: str | Path,
    output_dir: str | Path,
    *,
    weak_per_curated: int = 3,
    seed: int = 20261217,
) -> dict[str, Any]:
    """Keep all rows and attach weights for a target weak:curated sampling ratio.

    The corpus remains complete for tokenizer fitting and future epoch sampling.
    A trainer must consume metadata.sampling_weight to enforce the intended
    ratio; iterating every row once would still be weak-data dominated.
    """
    if weak_per_curated < 0:
        raise ValueError("weak_per_curated must be >= 0")
    curated_root, weak_root, output_root = Path(curated_dir), Path(weak_dir), Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    selected_by_split: dict[str, list[dict[str, Any]]] = {}
    report: dict[str, Any] = {
        "schema_version": 1,
        "method": "complete_corpus_with_weighted_sampling_metadata",
        "target_sampling_ratio": {
            "weak_per_curated": weak_per_curated,
            "meaning": "total weak sampling weight divided by total curated sampling weight",
        },
        "seed": seed,
        "splits": {},
        "training_gate": "NOT_APPROVED_REQUIRES_TOKEN_AND_INDEPENDENT_BENCHMARK_REVIEW",
    }

    group_splits: dict[str, str] = {}
    for split in SPLITS:
        curated = _read_rows(curated_root, split)
        weak = _read_rows(weak_root, split)
        curated, curated_dupes = _deduplicate(curated)
        weak, weak_dupes = _deduplicate(weak)
        weak_available = len(weak)

        for source_name, rows in (("curated", curated), ("weak", weak)):
            for row in rows:
                group = _group_id(row)
                if group:
                    previous = group_splits.setdefault(group, split)
                    if previous != split:
                        raise ValueError(f"Cross-split group leakage: {group!r} in {previous} and {split}")

        weak = sorted(weak, key=lambda row: (
            row["metadata"].get("category_signal", ""),
            row["metadata"].get("primary_language", ""),
            row["prompt"],
        ))
        curated = sorted(curated, key=lambda row: row["prompt"])
        weak_weight = (
            (len(curated) * weak_per_curated) / len(weak)
            if weak else 0.0
        )
        tagged = []
        for source_name, rows in (("curated", curated), ("weak", weak)):
            for row in rows:
                item = dict(row)
                item["metadata"] = dict(row["metadata"])
                item["metadata"]["dataset_source"] = source_name
                item["metadata"]["sampling_weight"] = (
                    1.0 if source_name == "curated" else weak_weight
                )
                tagged.append(item)

        tagged.sort(key=lambda row: hashlib.sha256(
            f"{seed}:{split}:{_group_id(row)}:{row['prompt']}".encode("utf-8")
        ).hexdigest())
        selected_by_split[split] = tagged
        source_counts = Counter(row["metadata"]["dataset_source"] for row in tagged)
        report["splits"][split] = {
            "curated_examples": source_counts.get("curated", 0),
            "weak_examples": source_counts.get("weak", 0),
            "total_examples": len(tagged),
            "weak_sampling_weight_per_example": round(weak_weight, 10),
            "effective_curated_sampling_share": (
                round(len(curated) / (len(curated) + len(weak) * weak_weight), 4)
                if curated or weak else 0.0
            ),
            "curated_duplicate_rows_removed": curated_dupes,
            "weak_duplicate_rows_removed": weak_dupes,
            "weak_rows_available_after_deduplication": weak_available,
            "weak_rows_retained": len(weak),
        }

    # Publish only after every split has passed validation and leakage checks.
    for split, rows in selected_by_split.items():
        final = output_root / f"{split}.jsonl.gz"
        temporary = output_root / f".{split}.jsonl.gz.tmp"
        with gzip.open(temporary, "wt", encoding="utf-8", newline="\n", compresslevel=6) as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        temporary.replace(final)

    report["total_examples"] = sum(item["total_examples"] for item in report["splits"].values())
    report["outputs"] = {split: str((output_root / f"{split}.jsonl.gz").resolve()) for split in SPLITS}
    (output_root / "mix-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report
