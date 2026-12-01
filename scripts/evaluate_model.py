"""Run the held-out LionAI planning evaluation against a local GGUF server."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from lionai.evaluation import load_evaluation_cases, score_plan
from lionai.planner import ProjectPlanner


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", help="Optional JSONL evaluation file.")
    parser.add_argument("--output", help="Write the JSON report to this path.")
    parser.add_argument("--fail-on-fallback", action="store_true",
                        help="Return non-zero if any case used the offline fallback.")
    args = parser.parse_args()

    planner = ProjectPlanner()
    results = []
    for case in load_evaluation_cases(args.cases):
        plan = planner.plan(case["prompt"])
        results.append({
            "prompt": case["prompt"],
            "project_name": plan.project_name,
            **score_plan(plan, case, planner.used_fallback),
            "fallback_reason": planner.fallback_reason,
        })

    count = len(results)
    report = {
        "cases": count,
        "technology_profile_detection_accuracy": sum(row["profile_match"] for row in results) / count if count else 0.0,
        "mean_required_path_recall": sum(row["required_path_recall"] for row in results) / count if count else 0.0,
        "fallback_count": sum(row["used_fallback"] for row in results),
        "results": results,
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 2 if args.fail_on_fallback and report["fallback_count"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
