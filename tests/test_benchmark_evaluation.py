import json

from lionai.data.benchmark_evaluation import evaluate_predictions


def test_benchmark_evaluation_checks_schema_and_required_anchors(tmp_path):
    benchmark = tmp_path / "benchmark.jsonl"
    benchmark.write_text(json.dumps({
        "id": "case1",
        "required_path_groups": [["app/main.py"], ["tests"], ["pyproject.toml"]],
    }) + "\n", encoding="utf-8")
    prediction = tmp_path / "predictions.jsonl"
    output = {
        "project_name": "TestProject",
        "summary": "Test",
        "files": [
            {"path": "app/main.py", "kind": "file"},
            {"path": "tests/test_main.py", "kind": "file"},
            {"path": "pyproject.toml", "kind": "file"},
        ],
    }
    prediction.write_text(json.dumps({"case_id": "case1", "output": json.dumps(output)}) + "\n",
                          encoding="utf-8")
    report = evaluate_predictions(benchmark, prediction)
    assert report["json_valid_rate"] == 1
    assert report["schema_valid_rate"] == 1
    assert report["mean_required_group_coverage"] == 1
