from lionai.jetbrains_dataset import (
    extract_structure, make_instruction, safe_repo_name, safe_tree_path,
)


def test_safe_tree_path_filters_traversal_and_secrets():
    assert not safe_tree_path("../outside.txt")
    assert not safe_tree_path(".env")
    assert not safe_tree_path("config/private-key.pem")
    assert not safe_tree_path("node_modules/pkg/index.js")
    assert safe_tree_path(".env.example")
    assert safe_tree_path("src/main.py")


def test_extract_structure_builds_parent_directories():
    tree = [
        {"path": "src", "type": "tree"},
        {"path": "src/api", "type": "tree"},
        {"path": "src/api/main.py", "type": "blob"},
        {"path": "README.md", "type": "blob"},
        {"path": ".env", "type": "blob"},
        {"path": "node_modules/pkg/index.js", "type": "blob"},
    ]
    directories, files = extract_structure(tree)
    assert directories == ["src", "src/api"]
    assert files == ["README.md", "src/api/main.py"]


def test_make_instruction_keeps_provenance_and_only_paths():
    row = {
        "full_name": "sample/demo-api",
        "name": "Demo API",
        "description": "A small REST API template.",
        "license": "MIT License",
        "topics": ["api", "python"],
        "html_url": "https://github.com/sample/demo-api",
    }
    item = make_instruction(row, "py", "train", ["src"], ["src/main.py"])
    assert item["expected_output"]["project_name"] == "demo-api"
    assert item["expected_output"]["files"] == ["src/main.py"]
    assert item["source_group"] == "sample/demo-api"
    assert item["metadata"]["source_code_downloaded"] is False
    assert "REST API" in item["input"]


def test_safe_repo_name_has_fallback():
    assert safe_repo_name("My Cool Project") == "my-cool-project"
    assert safe_repo_name("***") == "generated-project"
