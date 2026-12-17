import gzip
import json

from lionai.data.dataset_quality_audit import audit_dataset


def _write(path, category="web_application", language="Python"):
    row = {
        "prompt": "Create a small Python web app structure.",
        "target": json.dumps({
            "project_name": "TestApp",
            "summary": "Test project",
            "files": [
                {"path": "app", "kind": "directory"},
                {"path": "app/main.py", "kind": "file"},
            ],
        }),
        "metadata": {
            "category_signal": category,
            "primary_language": language,
            "framework_signal": None,
            "source_group_id": path.stem,
            "source_project_id": path.stem + "-2026",
        },
    }
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def test_audit_reports_splits_and_keeps_token_gate_blocked(tmp_path):
    for split in ("train", "validation", "holdout"):
        _write(tmp_path / f"{split}.jsonl.gz")
    report = audit_dataset(tmp_path)
    assert report["overall"]["examples"] == 3
    assert report["overall"]["invalid_examples"] == 0
    assert report["tokenization"]["status"] == "not_measured"
    assert report["training_gate"] == "BLOCKED_PENDING_TOKENIZER_AND_INDEPENDENT_EVALUATION"
