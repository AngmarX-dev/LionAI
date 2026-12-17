from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lionai.data.benchmark_evaluation import evaluate_predictions


def main() -> None:
    parser = argparse.ArgumentParser(description="Score LionAI model outputs on the independent benchmark.")
    parser.add_argument("--benchmark", default="evaluation/requirements_benchmark.jsonl")
    parser.add_argument("--predictions", required=True, help="JSONL: case_id and raw output")
    parser.add_argument("--output", default="artifacts/reports/benchmark-results.json")
    args = parser.parse_args()
    report = evaluate_predictions(args.benchmark, args.predictions)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "results"},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
