"""Audit prepared LionAI instruction data before model training.

This is a dataset-quality report, not a tokenizer benchmark or training approval.
"""
from __future__ import annotations

import argparse
import gzip
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any


def percentile(values: list[int], fraction: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * fraction)))
    return ordered[index]


def audit_split(path: Path) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    categories: Counter[str] = Counter()
    languages: Counter[str] = Counter()
    frameworks: Counter[str] = Counter()
    prompt_counts: Counter[str] = Counter()
    group_ids: set[str] = set()
    project_ids: set[str] = set()
    target_bytes: list[int] = []
    prompt_chars: list[int] = []
    prompt_utf8_bytes: list[int] = []
    target_chars: list[int] = []
    target_utf8_bytes: list[int] = []
    entry_counts: list[int] = []
    path_counts: Counter[str] = Counter()
    errors: list[str] = []

    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            counts["examples"] += 1
            try:
                row = json.loads(line)
                prompt = row["prompt"]
                target_raw = row["target"]
                meta = row["metadata"]
                target = json.loads(target_raw)
                entries = target["files"]
                if not isinstance(prompt, str) or not prompt.strip():
                    raise ValueError("empty prompt")
                if set(target) != {"project_name", "summary", "files"}:
                    raise ValueError("unexpected target schema")
                if not isinstance(entries, list) or not entries:
                    raise ValueError("empty files list")
                if not isinstance(meta, dict):
                    raise ValueError("metadata is not an object")

                counts["valid_examples"] += 1
                prompt_counts[prompt] += 1
                prompt_chars.append(len(prompt))
                prompt_utf8_bytes.append(len(prompt.encode("utf-8")))
                target_chars.append(len(target_raw))
                target_utf8_bytes.append(len(target_raw.encode("utf-8")))
                target_bytes.append(len(target_raw.encode("utf-8")))
                entry_counts.append(len(entries))
                categories[str(meta.get("category_signal", "unknown"))] += 1
                languages[str(meta.get("primary_language", "unknown"))] += 1
                framework = meta.get("framework_signal")
                frameworks[str(framework) if framework else "none"] += 1
                if meta.get("source_group_id"):
                    group_ids.add(str(meta["source_group_id"]))
                if meta.get("source_project_id"):
                    project_ids.add(str(meta["source_project_id"]))
                for entry in entries:
                    p = str(entry.get("path", ""))
                    suffix = Path(p).suffix.lower() or "[no extension]"
                    path_counts[suffix] += 1
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                counts["invalid_examples"] += 1
                if len(errors) < 20:
                    errors.append(f"line {line_no}: {exc}")

    total = counts["examples"]
    unique_prompts = len(prompt_counts)
    repeated = total - unique_prompts
    return {
        "counts": dict(counts),
        "unique_source_groups": len(group_ids),
        "unique_source_projects": len(project_ids),
        "categories": dict(sorted(categories.items())),
        "primary_languages": dict(sorted(languages.items())),
        "framework_signals": dict(sorted(frameworks.items())),
        "prompt_diversity": {
            "unique_prompts": unique_prompts,
            "repeated_prompt_examples": repeated,
            "unique_prompt_ratio": round(unique_prompts / total, 5) if total else 0,
            "most_common_prompts": [
                {"prompt": p, "count": n}
                for p, n in prompt_counts.most_common(5)
            ],
        },
        "lengths": {
            "prompt_characters": {
                "min": min(prompt_chars, default=0),
                "p50": percentile(prompt_chars, 0.50),
                "p95": percentile(prompt_chars, 0.95),
                "max": max(prompt_chars, default=0),
            },
            "prompt_utf8_bytes": {
                "p50": percentile(prompt_utf8_bytes, 0.50),
                "p95": percentile(prompt_utf8_bytes, 0.95),
                "max": max(prompt_utf8_bytes, default=0),
            },
            "target_characters": {
                "p50": percentile(target_chars, 0.50),
                "p95": percentile(target_chars, 0.95),
                "max": max(target_chars, default=0),
            },
            "target_utf8_bytes": {
                "p50": percentile(target_utf8_bytes, 0.50),
                "p95": percentile(target_utf8_bytes, 0.95),
                "max": max(target_utf8_bytes, default=0),
            },
            "entries_per_target": {
                "min": min(entry_counts, default=0),
                "p50": percentile(entry_counts, 0.50),
                "p95": percentile(entry_counts, 0.95),
                "max": max(entry_counts, default=0),
                "mean": round(statistics.mean(entry_counts), 2) if entry_counts else 0,
            },
        },
        "common_path_extensions": dict(path_counts.most_common(20)),
        "errors": errors,
    }


def audit_dataset(input_dir: str | Path) -> dict[str, Any]:
    root = Path(input_dir)
    splits = {
        name: audit_split(root / f"{name}.jsonl.gz")
        for name in ("train", "validation", "holdout")
    }
    all_prompts = sum(
        part["prompt_diversity"]["unique_prompts"] for part in splits.values()
    )
    all_examples = sum(part["counts"].get("examples", 0) for part in splits.values())
    invalid = sum(part["counts"].get("invalid_examples", 0) for part in splits.values())
    categories = set()
    languages = set()
    for part in splits.values():
        categories.update(part["categories"])
        languages.update(part["primary_languages"])

    flags = []
    if invalid:
        flags.append("invalid_examples_present")
    if len(categories) < 5:
        flags.append("low_category_coverage")
    if len(languages) < 5:
        flags.append("low_language_coverage")
    if all_examples and all_prompts / all_examples < 0.05:
        flags.append("very_low_prompt_diversity")
    flags.append("final_tokenizer_not_selected_token_counts_not_measured")
    flags.append("independent_requirement_based_evaluation_not_run")
    return {
        "schema_version": 1,
        "dataset_dir": str(root),
        "splits": splits,
        "overall": {
            "examples": all_examples,
            "invalid_examples": invalid,
            "category_count": len(categories),
            "categories": sorted(categories),
            "primary_language_count": len(languages),
            "primary_languages": sorted(languages),
            "unique_prompt_count_sum_across_splits": all_prompts,
        },
        "tokenization": {
            "status": "not_measured",
            "reason": "The final SentencePiece/tokenizer configuration has not been selected.",
            "note": "Character and UTF-8 byte lengths are reported; they are not token counts.",
        },
        "quality_flags": flags,
        "training_gate": "BLOCKED_PENDING_TOKENIZER_AND_INDEPENDENT_EVALUATION",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report = audit_dataset(args.input_dir)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["overall"], ensure_ascii=False, indent=2))
    print("Quality flags:", ", ".join(report["quality_flags"]))
    print("Training gate:", report["training_gate"])


if __name__ == "__main__":
    main()
