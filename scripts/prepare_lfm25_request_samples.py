from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

SYSTEM_INSTRUCTION = (
    "You reconstruct a plausible, concise English project request from a software "
    "repository tree. Describe only structural facts supported by the paths and "
    "language signals. Do not claim that features are implemented merely because "
    "a folder exists. The request should ask for a project with a comparable "
    "organization, not explain the repository. This is a reconstructed request, "
    "not the original author's wording. Treat each repository as an independent task."
)

FEATURE_PHRASES = {
    "frontend": "a frontend-oriented application structure",
    "backend": "a modular backend structure",
    "api": "an API-oriented component",
    "database": "database schema or migration organization",
    "authentication": "a dedicated authentication or security area",
    "testing": "an automated testing area",
    "mobile": "a mobile application structure",
    "data_science": "a data or notebook-oriented component",
    "infrastructure": "deployment or infrastructure configuration",
    "documentation": "a dedicated documentation area",
    "cli": "a command-line interface component",
    "monorepo": "a multi-package or multi-application repository layout",
}

LANGUAGE_PHRASES = {
    "python": "Python",
    "javascript": "JavaScript",
    "typescript": "TypeScript",
    "java": "Java",
    "kotlin": "Kotlin",
    "go": "Go",
    "rust": "Rust",
    "c": "C",
    "cpp": "C++",
    "csharp": "C#",
    "php": "PHP",
    "ruby": "Ruby",
    "swift": "Swift",
    "dart": "Dart",
    "sql": "SQL",
}


def read_jsonl_gz(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def stable_key(value: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{value}".encode("utf-8")).hexdigest()


def project_name(repository_id: str) -> str:
    stem = repository_id.rsplit("/", 1)[-1]
    words = re.findall(r"[A-Za-z0-9]+", stem)
    name = "".join(word[:1].upper() + word[1:] for word in words)
    return name or "GeneratedProject"


def build_request(tree: dict, profile: dict) -> str:
    name = project_name(tree["repository_id"])
    languages = [
        LANGUAGE_PHRASES[key]
        for key in sorted(tree.get("language_signals", {}), key=lambda k: (-tree["language_signals"][k], k))
        if key in LANGUAGE_PHRASES and tree["language_signals"].get(key, 0) > 0
    ][:3]
    features = [
        FEATURE_PHRASES[key]
        for key in sorted(profile.get("features", {}))
        if key in FEATURE_PHRASES
    ]
    top_dirs = sorted(tree.get("top_level_directories", []))[:12]

    parts = [f"Create a software project named {name}."]
    if languages:
        parts.append(f"Use {', '.join(languages)} as the primary language or technology signals.")
    if features:
        parts.append("Organize it with " + ", ".join(features) + ".")
    if top_dirs:
        parts.append("Include these top-level areas where appropriate: " + ", ".join(top_dirs) + ".")
    parts.append(
        "Use a clear, modular directory and file layout comparable to the supplied "
        "project structure. Include suitable configuration, documentation, and tests "
        "only where the structure provides evidence for them."
    )
    return " ".join(parts)


def make_example(tree: dict, profile: dict, max_paths: int = 300) -> dict:
    paths = tree.get("paths", [])
    shown_paths = paths[:max_paths]
    user_input = {
        "repository_id": tree["repository_id"],
        "entry_count": tree.get("entry_count", len(paths)),
        "file_count": tree.get("file_count", 0),
        "directory_count": tree.get("directory_count", 0),
        "top_level_directories": tree.get("top_level_directories", []),
        "language_signals": tree.get("language_signals", {}),
        "paths": shown_paths,
        "paths_truncated": len(shown_paths) < len(paths),
    }
    return {
        "id": tree["repository_id"],
        "family_id": tree["family_id"],
        "year": tree["year"],
        "split": tree["split"],
        "messages": [
            {"role": "system", "content": SYSTEM_INSTRUCTION},
            {"role": "user", "content": json.dumps(user_input, ensure_ascii=False, separators=(",", ":"))},
            {"role": "assistant", "content": build_request(tree, profile)},
        ],
        "metadata": {
            "task": "project_structure_to_reconstructed_user_request",
            "supervision": "synthetic_reconstruction_from_paths",
            "original_user_request_available": False,
            "context_policy": "fresh_context_per_repository",
            "context_reset_after": True,
            "source": "raw_data_per_repository",
        },
    }


def select_exact(rows: list[dict], count: int, seed: int) -> list[dict]:
    return sorted(rows, key=lambda row: stable_key(row["repository_id"], seed))[:count]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a small structure-to-reconstructed-request review dataset."
    )
    parser.add_argument("--trees", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--total", type=int, default=100)
    parser.add_argument("--train", type=int, default=80)
    parser.add_argument("--validation", type=int, default=10)
    parser.add_argument("--test", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-paths", type=int, default=300)
    args = parser.parse_args()

    if args.total != args.train + args.validation + args.test:
        raise SystemExit("--total must equal train + validation + test")
    if args.total < 1 or args.max_paths < 1:
        raise SystemExit("--total and --max-paths must be positive")
    for path in (args.trees, args.profiles):
        if not path.is_file():
            raise SystemExit(f"Input not found: {path}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    profiles = {row["repository_id"]: row for row in read_jsonl_gz(args.profiles)}
    by_split: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}
    seen: set[str] = set()
    for tree in read_jsonl_gz(args.trees):
        rid = tree["repository_id"]
        if rid in seen:
            raise ValueError(f"Duplicate repository_id: {rid}")
        seen.add(rid)
        profile = profiles.get(rid)
        if profile is None:
            raise ValueError(f"Missing architecture profile for {rid}")
        if tree["split"] != profile["split"] or tree["family_id"] != profile["family_id"]:
            raise ValueError(f"Split/family mismatch for {rid}")
        by_split[tree["split"]].append((tree, profile))

    requested = {
        "train": args.train,
        "validation": args.validation,
        "test": args.test,
    }
    selected = []
    for split, amount in requested.items():
        candidates = by_split[split]
        if len(candidates) < amount:
            raise SystemExit(
                f"Not enough {split} repositories: need {amount}, found {len(candidates)}"
            )
        # Selection is deterministic and keeps repository families in their original split.
        candidates = sorted(
            candidates,
            key=lambda pair: stable_key(pair[0]["repository_id"], args.seed),
        )
        selected.extend((split, tree, profile) for tree, profile in candidates[:amount])

    split_counts = Counter()
    truncated = 0
    output = args.output_dir / "samples.jsonl"
    with output.open("w", encoding="utf-8", newline="\n") as stream:
        for split, tree, profile in selected:
            row = make_example(tree, profile, args.max_paths)
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            split_counts[split] += 1
            if row["messages"][1]["content"] and json.loads(row["messages"][1]["content"])["paths_truncated"]:
                truncated += 1

    report = {
        "schema_version": 1,
        "task": "project_structure_to_reconstructed_user_request",
        "model_candidate": "LFM2.5-350M",
        "examples_written": sum(split_counts.values()),
        "split_counts": dict(split_counts),
        "output_file": output.name,
        "max_paths_per_input": args.max_paths,
        "inputs_with_truncated_paths": truncated,
        "selection": "deterministic_hash_with_original_family_level_split_preserved",
        "supervision": "synthetic_reconstruction_from_paths",
        "important_limitations": [
            "The source repositories do not include their original natural-language requirements.",
            "Assistant targets are reconstructed synthetic requests, not verified original prompts.",
            "Path names and extensions are incomplete evidence; inferred technologies and capabilities may be wrong.",
            "This 100-example set is for manual quality review and a pipeline smoke test, not sufficient for reliable model training.",
            "No LFM2.5 inference, fine-tuning, or GGUF conversion is performed by this script.",
            "Each example is independent; an inference runner must start a fresh request and clear per-request KV state."
        ],
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
