from lionai.evaluation import load_evaluation_cases, score_plan
from lionai.planner import fallback_plan


def test_evaluation_set_is_nontrivial_and_diverse():
    cases = load_evaluation_cases()
    assert len(cases) >= 12
    assert len({case["expected_profile"] for case in cases}) >= 8
    assert all(case["expected_profile"] == __import__("lionai.profiles", fromlist=["detect_profile"]).detect_profile(case["prompt"]).key for case in cases)


def test_score_reports_profile_and_required_path_recall():
    case = {
        "prompt": "Create a Rust CLI utility",
        "expected_profile": "rust",
        "required_paths": ["src/main.rs", "Cargo.toml", "tests/missing.rs"],
    }
    result = score_plan(fallback_plan(case["prompt"]), case)
    assert result["schema_valid"] is True
    assert result["profile_match"] is True
    assert 0.0 <= result["required_path_recall"] <= 1.0
    assert "tests/missing.rs" in result["required_paths_missing"]
