#!/usr/bin/env python
"""Prepare a canonical corpus from datasets/raw_data_per_repository."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lionai.data.raw_repository_corpus import prepare_raw_repository_corpus


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        default="datasets/raw_data_per_repository",
        help="Root containing <year>/*.csv repository snapshots.",
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts/datasets/repository-corpus",
        help="Output directory for train/validation/holdout JSONL.GZ.",
    )
    parser.add_argument("--min-entries", type=int, default=1)
    parser.add_argument(
        "--max-entries",
        type=int,
        default=None,
        help="Optional whole-snapshot limit; oversized snapshots are skipped, never truncated.",
    )
    args = parser.parse_args()

    report = prepare_raw_repository_corpus(
        args.input_dir,
        args.output_dir,
        min_entries=args.min_entries,
        max_entries=args.max_entries,
    )
    output = Path(args.output_dir) / "raw-corpus-report.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Report saved: {output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
