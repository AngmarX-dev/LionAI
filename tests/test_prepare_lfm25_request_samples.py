import json

from scripts.prepare_lfm25_request_samples import build_request, make_example, project_name


def sample_tree():
    return {
        "repository_id": "2026/flask-demo_2",
        "family_id": "flask-demo",
        "year": "2026",
        "split": "train",
        "entry_count": 4,
        "file_count": 2,
        "directory_count": 2,
        "top_level_directories": ["app", "tests"],
        "language_signals": {"python": 2},
        "paths": ["app", "app/routes.py", "tests", "tests/test_routes.py"],
    }


def sample_profile():
    return {
        "repository_id": "2026/flask-demo_2",
        "family_id": "flask-demo",
        "year": "2026",
        "split": "train",
        "features": {"backend": 0.5, "testing": 0.25},
    }


def test_project_name_is_generated_from_repository_id():
    assert project_name("2026/flask-demo_2") == "FlaskDemo2"


def test_output_is_reconstructed_user_request_not_architecture_json():
    row = make_example(sample_tree(), sample_profile())
    assert row["metadata"]["task"] == "project_structure_to_reconstructed_user_request"
    assert row["metadata"]["supervision"] == "synthetic_reconstruction_from_paths"
    assert row["metadata"]["original_user_request_available"] is False
    assert row["metadata"]["context_reset_after"] is True
    assert "Create a software project named FlaskDemo2." in row["messages"][2]["content"]
    assert "modular backend structure" in row["messages"][2]["content"]
    assert "automated testing area" in row["messages"][2]["content"]
    assert json.loads(row["messages"][1]["content"])["paths"] == sample_tree()["paths"]


def test_path_limit_is_recorded():
    tree = sample_tree()
    tree["paths"] = [f"src/module_{i}.py" for i in range(10)]
    row = make_example(tree, sample_profile(), max_paths=3)
    input_data = json.loads(row["messages"][1]["content"])
    assert len(input_data["paths"]) == 3
    assert input_data["paths_truncated"] is True


def test_build_request_does_not_claim_implementation():
    request = build_request(sample_tree(), sample_profile()).lower()
    assert "is implemented" not in request


def test_reconstructed_target_is_plain_text():
    row = make_example(sample_tree(), sample_profile())
    target = row["messages"][2]["content"]
    assert isinstance(target, str)
    assert target.startswith("Create a software project")
    assert not target.lstrip().startswith("{")
