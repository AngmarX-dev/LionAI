#!/usr/bin/env python
"""Validate instruction JSONL schemas, paths, and split isolation."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lionai.data.instruction_validation import validate_instruction_corpus


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default="artifacts/datasets/lionai-ready/instruction-corpus")
    parser.add_argument("--output", default="artifacts/datasets/lionai-ready/instruction-validation.json")
    args = parser.parse_args()
    report = validate_instruction_corpus(args.input_dir)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["valid"] and report["leakage_free"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
