from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Make the repository root importable when this file is executed directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lionai.data.dataset_quality_audit import audit_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit LionAI instruction data before training.")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report = audit_dataset(args.input_dir)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["overall"], ensure_ascii=False, indent=2))
    print("Quality flags:", ", ".join(report["quality_flags"]))
    print("Training gate:", report["training_gate"])


if __name__ == "__main__":
    main()
