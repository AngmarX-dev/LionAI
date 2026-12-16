#!/usr/bin/env python
"""Analyze language, framework candidates, categories, and architecture signals."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lionai.data.repository_analysis import analyze_repository_corpus


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        default="artifacts/datasets/repository-corpus",
        help="Directory containing train/validation/holdout JSONL.GZ files.",
    )
    parser.add_argument(
        "--output",
        default="artifacts/analysis/repository-signals.json",
        help="Path for the JSON analysis report.",
    )
    args = parser.parse_args()

    report = analyze_repository_corpus(args.input_dir)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(output)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nReport saved: {output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
