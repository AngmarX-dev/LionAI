#!/usr/bin/env python
"""Prepare compressed, leakage-aware repository-tree datasets."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lionai.data.repository_corpus import prepare_repository_corpus

DEFAULT_DATASET = (
    r"C:\Users\ehsan\Downloads\raw_data_per_repository"
    r"\lionai_training_dataset_clean.csv"
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", default="artifacts/datasets/repository-corpus")
    parser.add_argument(
        "--limit-projects",
        type=int,
        default=None,
        help="Optional snapshot limit for a smoke test; omit for the full dataset.",
    )
    args = parser.parse_args()
    report = prepare_repository_corpus(
        args.input,
        args.output_dir,
        max_snapshots=args.limit_projects,
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "preparation-report.json"
    temporary = report_path.with_name(report_path.name + ".tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(report_path)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nReport saved: {report_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
