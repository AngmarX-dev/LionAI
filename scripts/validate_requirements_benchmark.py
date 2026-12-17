from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lionai.data.benchmark_validation import validate_benchmark


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate LionAI's independent requirements benchmark.")
    parser.add_argument("--benchmark", default="evaluation/requirements_benchmark.jsonl")
    parser.add_argument("--seeds", default="datasets/requirements_seed/curated_project_seeds.jsonl")
    args = parser.parse_args()
    report = validate_benchmark(args.benchmark, args.seeds)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
