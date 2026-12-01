"""Audit LionAI's synthetic scratch corpus without modifying training data."""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "lionai" / "data" / "scratch"
TOKEN_RE = re.compile(r"[^\\W_]+", re.UNICODE)


def normalize_text(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).casefold()
    value = value.replace("\u200c", " ").replace("\u200d", " ")
    return " ".join(TOKEN_RE.findall(value))


def token_set(value: str) -> set[str]:
    return {token for token in normalize_text(value).split() if len(token) > 1}


def jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 1.0


def discover_files(data_dir: Path = DATA_DIR) -> list[Path]:
    return sorted(
        path for path in data_dir.glob("*.jsonl")
        if path.name.startswith(("instruction_batch_", "pretraining_batch_"))
    )


def audit_dataset(
    paths: Iterable[Path] | None = None,
    near_duplicate_threshold: float = 0.78,
) -> dict[str, Any]:
    files = list(paths) if paths is not None else discover_files()
    records: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    id_locations: dict[str, str] = {}
    exact_groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    language_counts: Counter[str] = Counter()
    domain_counts: Counter[str] = Counter()
    type_counts: Counter[str] = Counter()
    text_characters = 0
    language_missing = 0

    for path in files:
        kind = "instruction" if path.name.startswith("instruction_") else "pretraining"
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeError) as exc:
            errors.append({"file": str(path), "line": 0, "error": str(exc)})
            continue
        for line_number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append({
                    "file": str(path), "line": line_number,
                    "error": f"invalid JSON: {exc.msg}",
                })
                continue
            if not isinstance(item, dict):
                errors.append({"file": str(path), "line": line_number, "error": "record is not an object"})
                continue

            record_id = item.get("id")
            if not isinstance(record_id, str) or not record_id.strip():
                errors.append({"file": str(path), "line": line_number, "error": "missing/invalid id"})
            elif record_id in id_locations:
                errors.append({
                    "file": str(path), "line": line_number,
                    "error": f"duplicate id {record_id} (first in {id_locations[record_id]})",
                })
            else:
                id_locations[record_id] = str(path)

            text = item.get("input") if kind == "instruction" else item.get("text")
            if not isinstance(text, str) or not text.strip():
                errors.append({"file": str(path), "line": line_number, "error": "missing/empty input text"})
                text = ""
            if not isinstance(item.get("domain"), str) or not item["domain"].strip():
                errors.append({"file": str(path), "line": line_number, "error": "missing/invalid domain"})

            if kind == "instruction":
                expected = item.get("expected_output")
                if item.get("task") != "project_structure_generation":
                    errors.append({"file": str(path), "line": line_number, "error": "unexpected instruction task"})
                if not isinstance(item.get("language"), str) or not item["language"]:
                    errors.append({"file": str(path), "line": line_number, "error": "missing instruction language"})
                if not isinstance(expected, dict) or not isinstance(expected.get("project_name"), str):
                    errors.append({"file": str(path), "line": line_number, "error": "invalid expected_output"})
                elif not isinstance(expected.get("directories"), list) or not isinstance(expected.get("files"), list):
                    errors.append({"file": str(path), "line": line_number, "error": "expected_output needs directories/files"})
            else:
                if not isinstance(item.get("source"), str) or not item["source"]:
                    errors.append({"file": str(path), "line": line_number, "error": "missing provenance source"})
                # Older pretraining batches predate explicit language/review_status fields.
                if not item.get("language"):
                    language_missing += 1

            language = item.get("language") or "unspecified"
            language_counts[language] += 1
            domain_counts[item.get("domain") or "unspecified"] += 1
            type_counts[kind] += 1
            text_characters += len(text)
            normalized = normalize_text(text)
            if normalized:
                exact_groups[(kind, normalized)].append(record_id or f"{path}:{line_number}")
            records.append({
                "id": record_id or f"{path}:{line_number}",
                "kind": kind,
                "language": language,
                "text": text,
            })

    exact_duplicates = [
        {"kind": key[0], "ids": ids}
        for key, ids in exact_groups.items() if len(ids) > 1
    ]

    # Candidate generation is intentionally conservative and language/type scoped.
    # This is a lexical heuristic, not semantic duplicate detection.
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        if record["language"] != "unspecified":
            buckets[(record["kind"], record["language"])].append(record)
    near_duplicates: list[dict[str, Any]] = []
    for group in buckets.values():
        tokenized = [(r, token_set(r["text"])) for r in group]
        for index, (left_record, left_tokens) in enumerate(tokenized):
            if not left_tokens:
                continue
            for right_record, right_tokens in tokenized[index + 1:]:
                if not right_tokens:
                    continue
                score = jaccard(left_tokens, right_tokens)
                if score >= near_duplicate_threshold:
                    near_duplicates.append({
                        "left_id": left_record["id"],
                        "right_id": right_record["id"],
                        "language": left_record["language"],
                        "kind": left_record["kind"],
                        "jaccard": round(score, 4),
                    })

    return {
        "files_scanned": len(files),
        "records_scanned": len(records),
        "record_types": dict(sorted(type_counts.items())),
        "languages": dict(sorted(language_counts.items())),
        "domains": len(domain_counts),
        "domain_counts": dict(sorted(domain_counts.items())),
        "text_characters": text_characters,
        "records_without_language_metadata": language_missing,
        "unique_ids": len(id_locations),
        "exact_duplicate_groups": exact_duplicates,
        "near_duplicate_threshold": near_duplicate_threshold,
        "near_duplicate_candidates": near_duplicates,
        "errors": errors,
        "passed": not errors and not exact_duplicates,
        "notes": [
            "All scratch records are synthetic; this audit does not verify factual correctness.",
            "Near-duplicate candidates use token-set Jaccard and require human review.",
            "Evaluation data is not read or modified by this command.",
            "No training, filesystem scaffolding, or generated-code execution occurs.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit LionAI synthetic JSONL training corpus.")
    parser.add_argument("--threshold", type=float, default=0.78, help="near-duplicate Jaccard threshold")
    parser.add_argument("--json-out", type=Path, help="optional path for machine-readable report")
    args = parser.parse_args()
    if not 0.0 < args.threshold <= 1.0:
        parser.error("--threshold must be in (0, 1]")
    report = audit_dataset(near_duplicate_threshold=args.threshold)
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    print(rendered)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(rendered + "\n", encoding="utf-8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
