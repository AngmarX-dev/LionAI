from lionai.planner import ProjectPlanner, fallback_plan
from lionai.profiles import detect_profile


class BrokenModel:
    def complete_json(self, system_prompt: str, user_prompt: str) -> dict:
        raise RuntimeError("model server is offline")


def test_detects_typescript_web_profile():
    assert detect_profile("Build a React and TypeScript dashboard").key == "typescript-web"


def test_detects_go_profile():
    assert detect_profile("Create a Go API with Gin").key == "go"


def test_detects_cpp_profile():
    assert detect_profile("Build a C++ desktop application with CMake").key == "cpp"


def test_fallback_is_domain_aware():
    plan = fallback_plan("Create a Rust CLI tool")
    assert plan.project_name.endswith("-rust")
    assert "Cargo.toml" in [entry.path for entry in plan.files]


def test_planner_uses_fallback_when_model_is_unavailable():
    planner = ProjectPlanner(model=BrokenModel())
    plan = planner.plan("Create a Flutter mobile app")
    assert plan.project_name.endswith("-mobile")
    assert any("app/src" in entry.path for entry in plan.files)
    assert planner.used_fallback is True
    assert "offline" in planner.fallback_reason


def test_empty_prompt_is_rejected():
    import pytest

    with pytest.raises(ValueError):
        ProjectPlanner(model=BrokenModel()).plan("   ")
