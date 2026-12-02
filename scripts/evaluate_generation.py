"""Evaluate GGUF generation on fixed, unseen project briefs."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from lionai.structure_validation import extract_json_object, validate_project_tree

ROOT = Path(__file__).resolve().parents[1]
CASES = [
    {
        "id": "offline-recipe-mobile",
        "prompt": "Create an offline-first recipe collection mobile application for Android using Kotlin. Include app layers, local storage, tests, and documentation.",
    },
    {
        "id": "rust-backup-cli",
        "prompt": "Create a cross-platform Rust command-line backup utility with configuration, scheduling, file scanning, restore support, tests, and documentation.",
    },
    {
        "id": "godot-coop-puzzle",
        "prompt": "Create a 2D cooperative puzzle game in Godot 4 with scenes, scripts, assets, audio, UI, and automated tests.",
    },
]


def run_case(cli: Path, model: Path, grammar: Path, case: dict, threads: int) -> dict:
    prompt = (
        "<|user|>\n" + case["prompt"]
        + " Return JSON only with exactly project_name, summary, and files. "
        + "Each files entry must have path and kind (file or directory). "
        + "List every parent directory explicitly. Empty placeholders only."
        + "\n<|assistant|>\n"
    )
    command = [
        str(cli), "--model", str(model), "--grammar-file", str(grammar),
        "--prompt", prompt, "--n-predict", "256", "--ctx-size", "512",
        "--temp", "0.1", "--threads", str(threads),
        "--no-display-prompt", "--single-turn",
    ]
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=180, check=False)
    except subprocess.TimeoutExpired as exc:
        return {
            "id": case["id"], "returncode": None, "valid_json": False,
            "valid_tree": False, "error": f"inference timed out: {exc}",
        }
    raw = completed.stdout
    result = {"id": case["id"], "returncode": completed.returncode}
    if completed.returncode != 0:
        result.update({"valid_json": False, "valid_tree": False, "error": completed.stderr[-2000:]})
        return result
    try:
        payload = extract_json_object(raw)
        validate_project_tree(payload)
        result.update({
            "valid_json": True,
            "valid_tree": True,
            "project_name": payload["project_name"],
            "path_count": len(payload["files"]),
            "raw_output": raw[-12000:],
        })
    except (ValueError, json.JSONDecodeError) as exc:
        result.update({
            "valid_json": False,
            "valid_tree": False,
            "error": str(exc),
            "raw_output": raw[-12000:],
        })
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--llama-cli", type=Path, required=True)
    parser.add_argument("--grammar", type=Path, default=ROOT / "docs/project-tree.gbnf")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/evaluation/generation-report.json")
    args = parser.parse_args()
    reports = [
        run_case(args.llama_cli, args.model, args.grammar, case, args.threads)
        for case in CASES
    ]
    passed = sum(item.get("valid_tree", False) for item in reports)
    report = {
        "format_version": 1,
        "evaluation": "fixed unseen project briefs; not present in the training split",
        "cases": reports,
        "valid_tree_count": passed,
        "total_cases": len(reports),
        "pass_rate": passed / len(reports),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("valid_tree_count", "total_cases", "pass_rate")}, indent=2))
    return 0 if passed == len(reports) else 2


if __name__ == "__main__":
    raise SystemExit(main())
