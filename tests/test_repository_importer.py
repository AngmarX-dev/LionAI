import json

import pytest

from lionai.repository_importer import collect_local_tree, import_repository, make_record


def test_local_import_collects_paths_but_skips_generated_and_secret_dirs(tmp_path):
    repo = tmp_path / "demo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "main.py").write_text("SECRET SOURCE CONTENT", encoding="utf-8")
    (repo / "node_modules" / "pkg").mkdir(parents=True)
    (repo / "node_modules" / "pkg" / "index.js").write_text("ignored", encoding="utf-8")
    (repo / ".env").write_text("SECRET=never-read", encoding="utf-8")
    paths = {path for path, _ in collect_local_tree(repo)}
    assert "src/main.py" in paths
    assert not any(path.startswith("node_modules") for path in paths)
    assert ".env" not in paths


def test_make_record_uses_lionai_instruction_schema():
    record = make_record("owner/demo@main", "demo", [
        ("src", "directory"), ("src/main.py", "file"), ("tests/test_main.py", "file")
    ])
    assert record["domain"] == "repository-structure"
    assert record["source_group"] == "owner/demo@main"
    assert record["expected_output"]["project_name"] == "demo"
    assert record["expected_output"]["files"][1] == {"path": "src/main.py", "kind": "file"}
    assert "python" in record["input"]


def test_import_writes_jsonl_and_rejects_duplicate(tmp_path):
    repo = tmp_path / "sample"
    repo.mkdir()
    (repo / "README.md").write_text("not collected", encoding="utf-8")
    output = tmp_path / "data" / "instruction_batch_repositories.jsonl"
    report = import_repository(str(repo), output)
    stored = json.loads(output.read_text(encoding="utf-8").strip())
    assert report["source_contents_read"] is False
    assert stored["id"] == report["record_id"]
    with pytest.raises(ValueError, match="already imported"):
        import_repository(str(repo), output)


def test_empty_repository_is_rejected():
    with pytest.raises(ValueError, match="no eligible"):
        make_record("owner/empty@main", "empty", [])
