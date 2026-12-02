"""Audit LionAI repository-structure instruction data without modifying the corpus."""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "lionai" / "data" / "scratch"
TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
PROMPT_PREFIXES = (
    "create a project scaffold for:",
    "design a maintainable repository tree for this project:",
    "generate a focused starter repository layout for:",
    "plan the folders and empty files for a new project described as:",
)


def normalize_text(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).casefold()
    value = value.replace("\u200c", " ").replace("\u200d", " ")
    return " ".join(TOKEN_RE.findall(value))


def instruction_subject(value: str) -> str:
    """Remove repeated prompt boilerplate before comparing project descriptions."""
    text = unicodedata.normalize("NFKC", value).strip()
    lowered = text.casefold()
    for prefix in PROMPT_PREFIXES:
        if lowered.startswith(prefix):
            text = text[len(prefix):]
            break
    endings = (
        r"\.\s*choose a descriptive project name.*$",
        r"\.\s*return json with project_name.*$",
        r"\.\s*infer a suitable project name.*$",
        r"\.\s*infer a suitable root name.*$",
        r"\.\s*output only the project structure as json.*$",
        r"\.\s*select a meaningful project name.*$",
        r"\.\s*use sensible conventions.*$",
    )
    for ending in endings:
        text = re.sub(ending, "", text, flags=re.IGNORECASE | re.DOTALL)
    return normalize_text(text.strip(" .:;"))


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


def _validate_tree(files: Sequence[Any]) -> list[str]:
    errors: list[str] = []
    kinds: dict[str, str] = {}
    for index, entry in enumerate(files):
        if not isinstance(entry, dict):
            errors.append(f"files[{index}] must be an object")
            continue
        path, kind = entry.get("path"), entry.get("kind")
        if not isinstance(path, str) or not path.strip():
            errors.append(f"files[{index}] has missing/invalid path")
            continue
        if kind not in {"file", "directory"}:
            errors.append(f"files[{index}] has unsupported kind {kind!r}")
            continue
        normalized = path.replace("\\", "/")
        parts = normalized.split("/")
        if normalized.startswith("/") or re.match(r"^[A-Za-z]:", normalized) or any(
            part in {"", ".", ".."} for part in parts
        ):
            errors.append(f"files[{index}] has unsafe/non-relative path {path!r}")
            continue
        if normalized != path:
            errors.append(f"files[{index}] path must use normalized POSIX separators: {path!r}")
            continue
        if path in kinds:
            errors.append(f"duplicate path {path!r}")
        kinds[path] = kind

    for path, kind in kinds.items():
        parts = path.split("/")
        for depth in range(1, len(parts)):
            parent = "/".join(parts[:depth])
            if kinds.get(parent) == "file":
                errors.append(f"file used as parent: {parent!r} -> {path!r}")
            elif parent not in kinds:
                errors.append(f"missing parent directory: {parent!r} -> {path!r}")
        if kind == "file" and any(
            other.startswith(path + "/") for other in kinds
        ):
            errors.append(f"file has descendants: {path!r}")
    return errors


def audit_dataset(
    paths: Iterable[Path] | None = None,
    near_duplicate_threshold: float = 0.90,
) -> dict[str, Any]:
    files = list(paths) if paths is not None else discover_files()
    records: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    id_locations: dict[str, str] = {}
    exact_groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    language_counts: Counter[str] = Counter()
    domain_counts: Counter[str] = Counter()
    text_characters = 0
    source_groups: set[str] = set()
    tree_entries = 0
    missing_source_metadata = 0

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
                record_id = f"{path}:{line_number}"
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

            language = item.get("language")
            if not isinstance(language, str) or not language.strip():
                if kind == "pretraining":
                    # General prose/code-theory records are not tied to one programming language.
                    language = "general"
                else:
                    errors.append({"file": str(path), "line": line_number, "error": "missing/invalid language"})
                    language = "unspecified"
            language_counts[language] += 1
            domain_counts[item.get("domain") or "unspecified"] += 1
            text_characters += len(text)

            if kind == "instruction":
                expected = item.get("expected_output")
                if not isinstance(expected, dict):
                    errors.append({"file": str(path), "line": line_number, "error": "invalid expected_output"})
                else:
                    if not isinstance(expected.get("project_name"), str) or not expected["project_name"].strip():
                        errors.append({"file": str(path), "line": line_number, "error": "missing expected_output.project_name"})
                    if not isinstance(expected.get("summary"), str) or not expected["summary"].strip():
                        errors.append({"file": str(path), "line": line_number, "error": "missing expected_output.summary"})
                    tree = expected.get("files")
                    directories = expected.get("directories", [])
                    if isinstance(tree, list) and tree and all(isinstance(entry, dict) for entry in tree):
                        normalized_tree = list(tree)
                    elif (
                        isinstance(tree, list)
                        and all(isinstance(entry, str) for entry in tree)
                        and isinstance(directories, list)
                        and all(isinstance(entry, str) for entry in directories)
                    ):
                        # Older synthetic batches store directory and file paths separately.
                        normalized_tree = (
                            [{"path": entry, "kind": "directory"} for entry in directories]
                            + [{"path": entry, "kind": "file"} for entry in tree]
                        )
                        known_paths = {entry["path"] for entry in normalized_tree}
                        for entry in list(normalized_tree):
                            parent = entry["path"].rpartition("/")[0]
                            while parent:
                                if parent not in known_paths:
                                    normalized_tree.append({"path": parent, "kind": "directory"})
                                    known_paths.add(parent)
                                parent = parent.rpartition("/")[0]
                    else:
                        normalized_tree = []
                    if not normalized_tree:
                        errors.append({"file": str(path), "line": line_number, "error": "expected_output must contain at least one valid file or directory path"})
                    else:
                        tree_entries += len(normalized_tree)
                        for problem in _validate_tree(normalized_tree):
                            errors.append({"file": str(path), "line": line_number, "error": problem})
                source_group = item.get("source_group")
                source_repository = item.get("source_repository")
                metadata = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
                provenance = metadata.get("source")
                if not isinstance(source_group, str) or not source_group.strip():
                    if isinstance(provenance, str) and provenance.strip():
                        source_group = f"{provenance}:{record_id}"
                    else:
                        errors.append({"file": str(path), "line": line_number, "error": "missing source_group"})
                        missing_source_metadata += 1
                source_groups.add(source_group.casefold())
                if not isinstance(source_repository, str) or not source_repository.strip():
                    if not isinstance(provenance, str) or not provenance.strip():
                        errors.append({"file": str(path), "line": line_number, "error": "missing source_repository"})
                        missing_source_metadata += 1
                subject = instruction_subject(text)
                normalized = subject or normalize_text(text)
            else:
                if not isinstance(item.get("source"), str) or not item["source"].strip():
                    errors.append({"file": str(path), "line": line_number, "error": "missing provenance source"})
                normalized = normalize_text(text)

            if normalized:
                exact_groups[(kind, normalized)].append(record_id)
            records.append({
                "id": record_id,
                "kind": kind,
                "language": language,
                "text": normalized,
            })

    exact_duplicates = [
        {"kind": key[0], "normalized_input": key[1], "ids": ids}
        for key, ids in exact_groups.items() if len(ids) > 1
    ]

    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        if record["language"] != "unspecified":
            buckets[(record["kind"], record["language"])].append(record)
    near_duplicates: list[dict[str, Any]] = []
    for group in buckets.values():
        tokenized = [(record, token_set(record["text"])) for record in group]
        for index, (left_record, left_tokens) in enumerate(tokenized):
            if not left_tokens:
                continue
            for right_record, right_tokens in tokenized[index + 1:]:
                # Repeated IDs are reported as data-integrity errors above; do not
                # compare a record with another copy of itself as a near-duplicate.
                if left_record["id"] == right_record["id"] or not right_tokens:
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
        "format_version": 2,
        "files_scanned": len(files),
        "records_scanned": len(records),
        "record_types": {"instruction": sum(r["kind"] == "instruction" for r in records),
                         "pretraining": sum(r["kind"] == "pretraining" for r in records)},
        "languages": dict(sorted(language_counts.items())),
        "domains": len(domain_counts),
        "domain_counts": dict(sorted(domain_counts.items())),
        "text_characters": text_characters,
        "unique_ids": len(id_locations),
        "source_groups": len(source_groups),
        "tree_entries": tree_entries,
        "records_missing_source_metadata": missing_source_metadata,
        "exact_duplicate_groups": exact_duplicates,
        "near_duplicate_threshold": near_duplicate_threshold,
        "near_duplicate_candidates": near_duplicates,
        "errors": errors,
        "passed": not errors,
        "notes": [
            "Instruction records are validated against expected_output.files[{path, kind}].",
            "Near-duplicate comparison strips the shared prompt template and compares project descriptions.",
            "Near-duplicate candidates require human review; lexical similarity is not semantic verification.",
            "This audit does not verify whether a repository tree is an ideal scaffold for its description.",
            "Evaluation data is not read or modified by this command.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit LionAI JSONL training data.")
    parser.add_argument("--threshold", type=float, default=0.90, help="near-duplicate Jaccard threshold")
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
