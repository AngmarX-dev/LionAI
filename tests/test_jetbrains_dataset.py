from lionai.jetbrains_dataset import (
    extract_structure, make_instruction, safe_repo_name, safe_tree_path, fetch_repository_tree_git,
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
    assert item["expected_output"]["files"] == [
        {"path": "src", "kind": "directory"},
        {"path": "src/main.py", "kind": "file"},
    ]
    assert set(item["expected_output"]) == {"project_name", "summary", "files"}
    assert item["source_group"] == "sample/demo-api"
    assert item["metadata"]["source_code_downloaded"] is False
    assert "REST API" in item["input"]


def test_safe_repo_name_has_fallback():
    assert safe_repo_name("My Cool Project") == "my-cool-project"
    assert safe_repo_name("***") == "generated-project"


def test_git_tree_fallback_path_parser_uses_nul_delimiters(monkeypatch, tmp_path):
    import subprocess
    import lionai.jetbrains_dataset as module

    calls = []

    def fake_run(args, **kwargs):
        calls.append(args)
        if args[1] == "clone":
            return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(
            args, 0, stdout=b"src/main.py\0README.md\0", stderr=b""
        )

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    monkeypatch.setattr(module.tempfile, "TemporaryDirectory",
                        lambda **kwargs: __import__("contextlib").nullcontext(str(tmp_path)))
    tree = fetch_repository_tree_git("owner/repo")
    assert [entry["path"] for entry in tree] == ["src/main.py", "README.md"]
    assert "--filter=blob:none" in calls[0]
    assert "--no-checkout" in calls[0]


def test_same_repository_splits_get_distinct_ids_but_same_group():
    row = {
        "full_name": "sample/shared-template",
        "name": "Shared Template",
        "description": "A reusable project template.",
        "license": "MIT License",
        "topics": ["template"],
    }
    train = make_instruction(row, "py", "train", ["src"], ["src/main.py"])
    dev = make_instruction(row, "py", "dev", ["src"], ["src/main.py"])
    assert train["id"] != dev["id"]
    assert train["source_group"] == dev["source_group"]
