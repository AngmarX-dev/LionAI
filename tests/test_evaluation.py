from lionai.evaluation import evaluate_fallback, load_evaluation_cases, score_plan
from lionai.planner import fallback_plan
from lionai.profiles import detect_profile


def test_blind_evaluation_set_is_diverse_and_profile_labels_are_consistent():
    cases = load_evaluation_cases()
    assert len(cases) >= 12
    assert len({case["expected_profile"] for case in cases}) >= 10
    assert all(case["expected_profile"] == detect_profile(case["prompt"]).key for case in cases)


def test_score_reports_profile_and_required_path_recall():
    case = {
        "prompt": "Create a Rust CLI utility",
        "expected_profile": "rust",
        "required_paths": ["src/main.rs", "Cargo.toml", "tests/missing.rs"],
    }
    result = score_plan(fallback_plan(case["prompt"]), case)
    assert result["schema_valid"] is True
    assert result["structural_valid"] is True
    assert result["profile_match"] is True
    assert 0.0 <= result["required_path_recall"] <= 1.0
    assert "tests/missing.rs" in result["required_paths_missing"]


def test_fallback_evaluation_reports_aggregate_metrics_without_model_server():
    report = evaluate_fallback(load_evaluation_cases())
    assert report["case_count"] >= 12
    assert 0.0 <= report["profile_accuracy"] <= 1.0
    assert 0.0 <= report["mean_required_path_recall"] <= 1.0
    assert report["structural_valid_rate"] == 1.0
    assert all(case["metrics"]["used_fallback"] for case in report["cases"])


def test_cli_writes_parseable_json_with_trailing_newline(tmp_path):
    import json
    import subprocess
    import sys

    output = tmp_path / "nested" / "report.json"
    subprocess.run(
        [sys.executable, "scripts/evaluate_scaffolds.py", "--output", str(output)],
        check=True,
        capture_output=True,
        text=True,
    )
    raw = output.read_bytes()
    assert raw.endswith(b"\\n")
    report = json.loads(raw)
    assert report["scope_note"].startswith("Scores the deterministic")
