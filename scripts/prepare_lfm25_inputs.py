from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

SYSTEM_INSTRUCTION = (
    "Analyze a software repository from its directory and file paths. "
    "Return only JSON matching the requested schema. Treat path-derived features "
    "as evidence, not certainty. Never invent files, dependencies, or user requirements. "
    "Every repository is an independent task: use only the current repository input and "
    "do not carry facts, paths, or assumptions over from a previous repository."
)

def read_jsonl_gz(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)

def make_example(tree: dict, profile: dict) -> dict:
    paths = tree.get("paths", [])
    # Keep every path in the training input; this is path-only supervision.
    user_input = {
        "repository_id": tree["repository_id"],
        "entry_count": tree.get("entry_count", len(paths)),
        "file_count": tree.get("file_count", 0),
        "directory_count": tree.get("directory_count", 0),
        "top_level_directories": tree.get("top_level_directories", []),
        "language_signals": tree.get("language_signals", {}),
        "paths": paths,
    }
    target = {
        "repository_id": profile["repository_id"],
        "architecture_features": profile.get("features", {}),
        "feature_evidence": profile.get("feature_evidence", {}),
        "language_signals": profile.get("language_signals", []),
        "top_level_directories": profile.get("top_level_directories", []),
        "file_count": profile.get("file_count", 0),
        "directory_count": profile.get("directory_count", 0),
        "labeling": "weak_path_evidence",
    }
    return {
        "id": tree["repository_id"],
        "family_id": tree["family_id"],
        "year": tree["year"],
        "split": tree["split"],
        "messages": [
            {"role": "system", "content": SYSTEM_INSTRUCTION},
            {"role": "user", "content": json.dumps(user_input, ensure_ascii=False, separators=(",", ":"))},
            {"role": "assistant", "content": json.dumps(target, ensure_ascii=False, separators=(",", ":"))},
        ],
        "metadata": {
            "task": "repository_structure_analysis",
            "context_policy": "fresh_context_per_repository",
            "context_reset_after": True,
            "supervision": "weak_path_evidence",
            "source": "raw_data_per_repository",
        },
    }

def main():
    parser = argparse.ArgumentParser(description="Build per-repository LFM2.5 SFT inputs from path-only repository data.")
    parser.add_argument("--trees", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    for path in (args.trees, args.profiles):
        if not path.is_file():
            raise SystemExit(f"Input not found: {path}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    profiles = {row["repository_id"]: row for row in read_jsonl_gz(args.profiles)}
    counts, feature_counts = Counter(), Counter()
    seen = set()
    outputs = {}
    for split in ("train", "validation", "test"):
        outputs[split] = gzip.open(args.output_dir / f"{split}.jsonl.gz", "wt", encoding="utf-8", newline="\n", compresslevel=6)

    try:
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
            split = tree["split"]
            if split not in outputs:
                raise ValueError(f"Unexpected split {split}")
            example = make_example(tree, profile)
            outputs[split].write(json.dumps(example, ensure_ascii=False, separators=(",", ":")) + "\n")
            counts[split] += 1
            feature_counts.update(profile.get("features", {}).keys())
    finally:
        for stream in outputs.values():
            stream.close()

    missing = sorted(set(profiles) - seen)
    if missing:
        raise ValueError(f"Profiles without tree records: {len(missing)}")
    report = {
        "schema_version": 1,
        "format": "chat_messages_jsonl_gzip",
        "examples_written": sum(counts.values()),
        "split_counts": dict(counts),
        "architecture_feature_counts": dict(feature_counts.most_common()),
        "supervision": "weak_path_evidence",
        "context_policy": {
            "mode": "independent_request_per_repository",
            "send_history": False,
            "reset_kv_cache_after_each_repository": True,
            "note": "The inference runner must submit each repository as a new request and clear/release its conversation/KV state before the next repository. Dataset rows are not a continuing chat."
        },
        "model": "LFM2.5-350M candidate; no model inference or weight training occurs in this preparation step",
        "limitations": [
            "The raw CSV files contain repository paths, not original natural-language user requests.",
            "Targets are weak labels derived from paths and filenames, not verified ground truth.",
            "These examples teach repository-structure analysis; they do not directly teach request-to-project generation.",
            "Review label quality and benchmark before using these examples for fine-tuning.",
            "Each repository example is independent; inference must not reuse prior conversation history or KV-cache state."
        ],
    }
    (args.output_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
