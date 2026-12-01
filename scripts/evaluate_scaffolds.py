"""Run the held-out, offline scaffold evaluation and emit a JSON report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from lionai.evaluation import evaluate_fallback, load_evaluation_cases


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=None, help="JSONL evaluation cases")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON report path")
    args = parser.parse_args()

    report = evaluate_fallback(load_evaluation_cases(args.cases))
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
