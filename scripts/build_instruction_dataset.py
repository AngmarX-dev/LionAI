#!/usr/bin/env python
"""Build a bilingual instruction dataset from the prepared repository corpus."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lionai.data.instruction_dataset import build_instruction_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        default="artifacts/datasets/repository-corpus",
        help="Directory containing train/validation/holdout JSONL.GZ files.",
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts/datasets/instruction-corpus",
        help="Destination for bilingual instruction JSONL.GZ files and report.",
    )
    parser.add_argument("--min-entries", type=int, default=5)
    parser.add_argument("--max-entries", type=int, default=128)
    args = parser.parse_args()

    report = build_instruction_dataset(
        args.input_dir,
        args.output_dir,
        min_entries=args.min_entries,
        max_entries=args.max_entries,
    )
    report_path = Path(args.output_dir) / "instruction-report.json"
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
