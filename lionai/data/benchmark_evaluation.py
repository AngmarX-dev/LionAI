"""Score raw LionAI predictions against the independent requirements benchmark."""
from __future__ import annotations

import json
from pathlib import Path, PurePosixPath
from typing import Any


def _safe_path(value: Any) -> bool:
    if not isinstance(value, str) or not value or "\\" in value:
        return False
    path = PurePosixPath(value)
    return not path.is_absolute() and all(part not in ("", ".", "..") for part in path.parts)


def evaluate_predictions(benchmark_path: str | Path, predictions_path: str | Path) -> dict[str, Any]:
    benchmark = {}
    with Path(benchmark_path).open(encoding="utf-8") as handle:
        for line in handle:
            case = json.loads(line)
            benchmark[case["id"]] = case

    predictions = {}
    with Path(predictions_path).open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            predictions[str(row["case_id"])] = row.get("output", "")

    results = []
    for case_id, case in benchmark.items():
        raw = predictions.get(case_id)
        result = {
            "case_id": case_id,
            "present": raw is not None,
            "json_valid": False,
            "schema_valid": False,
            "paths_safe": False,
            "duplicate_paths": 0,
            "required_groups_passed": 0,
            "required_groups_total": len(case["required_path_groups"]),
        }
        if raw is not None:
            try:
                output = json.loads(raw) if isinstance(raw, str) else raw
                result["json_valid"] = True
                if isinstance(output, dict) and set(output) == {"project_name", "summary", "files"}:
                    files = output["files"]
                    if (
                        isinstance(output["project_name"], str) and output["project_name"].strip()
                        and isinstance(output["summary"], str) and output["summary"].strip()
                        and isinstance(files, list) and files
                        and all(isinstance(item, dict) and set(item) == {"path", "kind"}
                                and item["kind"] in ("file", "directory")
                                for item in files)
                    ):
                        result["schema_valid"] = True
                        paths = [item["path"] for item in files]
                        result["paths_safe"] = all(_safe_path(path) for path in paths)
                        result["duplicate_paths"] = len(paths) - len(set(paths))
                        normalized = [p for p in paths if _safe_path(p)]
                        for group in case["required_path_groups"]:
                            if any(
                                any(path == anchor or path.startswith(anchor.rstrip("/") + "/")
                                    for path in normalized)
                                for anchor in group
                            ):
                                result["required_groups_passed"] += 1
            except (json.JSONDecodeError, TypeError, ValueError):
                pass
        result["required_group_coverage"] = (
            round(result["required_groups_passed"] / result["required_groups_total"], 4)
            if result["required_groups_total"] else 1.0
        )
        results.append(result)

    present = [item for item in results if item["present"]]
    return {
        "benchmark_cases": len(benchmark),
        "predictions_received": len(predictions),
        "cases_present": len(present),
        "json_valid_rate": round(sum(x["json_valid"] for x in present) / len(present), 4) if present else 0,
        "schema_valid_rate": round(sum(x["schema_valid"] for x in present) / len(present), 4) if present else 0,
        "safe_path_rate": round(sum(x["paths_safe"] for x in present) / len(present), 4) if present else 0,
        "mean_required_group_coverage": round(sum(x["required_group_coverage"] for x in present) / len(present), 4) if present else 0,
        "total_duplicate_paths": sum(x["duplicate_paths"] for x in present),
        "results": results,
    }
