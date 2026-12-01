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
    assert detect_profile("Build a C++ desktop application with CMake").key == "desktop"


def test_detects_specific_domains_before_language_profiles():
    assert detect_profile("Create a Unity game in C#").key == "game"
    assert detect_profile("Build an ESP32 firmware project in C").key == "embedded"
    assert detect_profile("Create Terraform and Kubernetes infrastructure").key == "infrastructure"
    assert detect_profile("Build a Qt desktop application in C++").key == "desktop"


def test_fallback_is_domain_aware():
    plan = fallback_plan("Create a Rust CLI tool")
    assert plan.project_name.endswith("-rust")
    assert "Cargo.toml" in [entry.path for entry in plan.files]


def test_fallback_retrieves_flask_authentication_template():
    plan = fallback_plan("Create a Flask website with login and dashboard")
    paths = {entry.path for entry in plan.files}
    assert "app/routes/auth.py" in paths
    assert "app/templates/base.html" in paths
    assert "requirements.txt" in paths
    assert plan.project_name.startswith("flask-website-")


def test_fallback_retrieves_react_dashboard_template():
    plan = fallback_plan("Build a React TypeScript admin dashboard")
    paths = {entry.path for entry in plan.files}
    assert "src/components/Sidebar.tsx" in paths
    assert "src/features/analytics/AnalyticsPage.tsx" in paths
    assert "package.json" in paths


def test_fallback_retrieves_unity_game_template():
    plan = fallback_plan("Create a Unity 2D platformer game project")
    paths = {entry.path for entry in plan.files}
    assert "Assets/Scenes/MainMenu.unity" in paths
    assert "Assets/Scripts/Player/PlayerController.cs" in paths
    assert "Packages/manifest.json" in paths


def test_fallback_supports_game_projects_without_matching_template():
    plan = fallback_plan("Create a Godot game project")
    paths = [entry.path for entry in plan.files]
    assert plan.project_name.endswith("-game")
    assert "Assets/Scripts/Core/GameManager.cs" in paths


def test_fallback_supports_embedded_projects():
    plan = fallback_plan("Create ESP32 firmware")
    paths = [entry.path for entry in plan.files]
    assert plan.project_name.endswith("-embedded")
    assert "platformio.ini" in paths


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
