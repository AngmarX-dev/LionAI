#!/usr/bin/env python
"""Run the complete raw-tree -> instruction-corpus preparation pipeline."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lionai.data.raw_repository_corpus import prepare_raw_repository_corpus
from lionai.data.repository_analysis import analyze_repository_corpus
from lionai.data.instruction_dataset import build_instruction_dataset\nfrom lionai.data.instruction_validation import validate_instruction_corpus


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", default="datasets/raw_data_per_repository")
    parser.add_argument("--output-dir", default="artifacts/datasets/lionai-ready")
    parser.add_argument("--min-entries", type=int, default=5)
    parser.add_argument("--max-entries", type=int, default=128)
    args = parser.parse_args()

    root = Path(args.output_dir)
    corpus_dir = root / "repository-corpus"
    instruction_dir = root / "instruction-corpus"

    raw_report = prepare_raw_repository_corpus(
        args.raw_dir, corpus_dir, min_entries=1
    )
    analysis = analyze_repository_corpus(corpus_dir)
    instruction = build_instruction_dataset(
        corpus_dir,
        instruction_dir,
        min_entries=args.min_entries,
        max_entries=args.max_entries,
    )
    validation = validate_instruction_corpus(instruction_dir)
    _write_json(root / "instruction-validation.json", validation)
    summary = {
        "pipeline": "raw_repository_csv_to_bilingual_instruction_jsonl",
        "raw_corpus": raw_report,
        "repository_analysis": analysis,
        "instruction_dataset": instruction,
        "instruction_validation": validation,
        "training_gate": {
            "ready_for_model_training": False,
            "reason": (
                "Review weak-label coverage, split counts, token-length distribution, "
                "JSON validity, and independent prompt evaluation before training."
            ),
        },
    }
    _write_json(root / "PREPARATION_SUMMARY.json", summary)
    print(json.dumps({
        "raw_snapshots": raw_report["snapshots_written"],
        "raw_entries": raw_report["entries_written"],
        "instruction_examples": instruction["total_examples"],
        "accepted_projects": instruction["total_accepted_projects"],
        "validation_valid": validation["valid"],
        "leakage_free": validation["leakage_free"],
        "skipped": instruction["skipped"],
        "summary": str((root / "PREPARATION_SUMMARY.json").resolve()),
        "training_gate": "NOT APPROVED — complete quality/evaluation checks first",
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
