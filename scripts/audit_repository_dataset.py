#!/usr/bin/env python
"""Run the streaming audit for LionAI's repository-tree CSV."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lionai.data.csv_audit import audit_repository_csv, write_json_atomic

DEFAULT_DATASET = (
    r"C:\Users\ehsan\Downloads\raw_data_per_repository"
    r"\lionai_training_dataset_clean.csv"
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=DEFAULT_DATASET, help="Source CSV path")
    parser.add_argument(
        "--output",
        default="artifacts/data-audit/repository-dataset-report.json",
        help="JSON report destination",
    )
    parser.add_argument("--sample-limit", type=int, default=5)
    args = parser.parse_args()

    try:
        report = audit_repository_csv(args.input, sample_limit=args.sample_limit)
        output = write_json_atomic(report, args.output)
    except (OSError, ValueError, csv.Error) as exc:
        print(f"Dataset audit failed: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nReport saved: {output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
