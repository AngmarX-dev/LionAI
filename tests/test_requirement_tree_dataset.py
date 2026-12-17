import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "validate_requirement_tree_dataset.py"


def test_seed_dataset_is_valid(tmp_path):
    source = ROOT / "datasets" / "curated_requirement_tree_seed.jsonl"
    report = tmp_path / "report.json"
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--input", str(source), "--report", str(report)],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["valid"] is True
    assert payload["examples"] >= 10
    assert payload["unique_families"] >= 10
    assert payload["labeling"] == "curated_seed"


def test_rejects_parent_traversal(tmp_path):
    source = tmp_path / "bad.jsonl"
    source.write_text(json.dumps({
        "id": "bad-1",
        "family": "test",
        "prompt": "Make a project",
        "target": {
            "project_name": "BadProject",
            "project_type": "test",
            "paths": [["../escape.txt", "file"]],
        },
    }) + "\\n", encoding="utf-8")
    report = tmp_path / "report.json"
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--input", str(source), "--report", str(report)],
        capture_output=True, text=True,
    )
    assert result.returncode == 1
    assert "unsafe or non-normalized path" in report.read_text(encoding="utf-8")
