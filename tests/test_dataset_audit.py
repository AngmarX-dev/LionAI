import json

from lionai.dataset_audit import audit_dataset, jaccard, normalize_text


def _instruction(record_id="repo-1", prompt="Create a scaffold for a notes app.", files=None):
    return {
        "id": record_id,
        "domain": "repository-structure",
        "language": "python",
        "source_group": f"owner/{record_id}@main",
        "source_repository": f"owner/{record_id}@main",
        "input": prompt,
        "expected_output": {
            "project_name": "notes-app",
            "summary": "Starter scaffold for a notes application.",
            "files": files or [
                {"path": "src", "kind": "directory"},
                {"path": "src/main.py", "kind": "file"},
            ],
        },
    }


def test_normalization_handles_persian_joiners_and_case():
    assert normalize_text("LionAI\u200c CPU  TEST") == normalize_text("lionai cpu test")


def test_jaccard_is_stable():
    assert jaccard({"a", "b"}, {"b", "c"}) == 1 / 3
    assert jaccard(set(), set()) == 1.0


def test_audit_accepts_current_repository_instruction_schema(tmp_path):
    source = tmp_path / "instruction_batch_repositories.jsonl"
    source.write_text(json.dumps(_instruction(), ensure_ascii=False) + "\n", encoding="utf-8")
    report = audit_dataset([source])
    assert report["passed"] is True
    assert report["records_scanned"] == 1
    assert report["record_types"] == {"instruction": 1, "pretraining": 0}
    assert report["tree_entries"] == 2


def test_audit_reports_duplicate_ids_and_invalid_json(tmp_path):
    source = tmp_path / "instruction_batch_repositories.jsonl"
    row = _instruction("same")
    source.write_text(
        json.dumps(row) + "\n" + json.dumps(row) + "\n{broken\n",
        encoding="utf-8",
    )
    report = audit_dataset([source])
    assert report["passed"] is False
    assert any("duplicate id" in error["error"] for error in report["errors"])
    assert any("invalid JSON" in error["error"] for error in report["errors"])


def test_audit_detects_duplicate_descriptions_after_prompt_template_removal(tmp_path):
    source = tmp_path / "instruction_batch_repositories.jsonl"
    first = _instruction("a", "Create a project scaffold for: A notes app. Choose a descriptive project name and return JSON.")
    second = _instruction("b", "Create a project scaffold for: A notes app. Choose a descriptive project name and return JSON.")
    source.write_text(
        json.dumps(first) + "\n" + json.dumps(second) + "\n",
        encoding="utf-8",
    )
    report = audit_dataset([source])
    assert len(report["exact_duplicate_groups"]) == 1


def test_audit_rejects_unsafe_paths_and_file_parent_conflicts(tmp_path):
    source = tmp_path / "instruction_batch_repositories.jsonl"
    row = _instruction(files=[
        {"path": "../outside.txt", "kind": "file"},
        {"path": "config.py", "kind": "file"},
        {"path": "config.py/settings.json", "kind": "file"},
    ])
    source.write_text(json.dumps(row) + "\n", encoding="utf-8")
    report = audit_dataset([source])
    assert report["passed"] is False
    assert any("unsafe/non-relative path" in error["error"] for error in report["errors"])
    assert any("file used as parent" in error["error"] for error in report["errors"])


def test_audit_checks_pretraining_provenance(tmp_path):
    source = tmp_path / "pretraining_batch_001.jsonl"
    source.write_text(json.dumps({
        "id": "p-1", "domain": "architecture",
        "text": "A modular system has boundaries.", "source": "synthetic_authored_for_lionai",
    }) + "\n", encoding="utf-8")
    report = audit_dataset([source])
    assert report["passed"] is True
    assert report["record_types"] == {"instruction": 0, "pretraining": 1}


def test_audit_accepts_legacy_synthetic_tree_and_metadata_provenance(tmp_path):
    source = tmp_path / "instruction_batch_012.jsonl"
    row = {
        "id": "forge-1",
        "domain": "folder-only",
        "language": "en",
        "input": "Create a folder-only research project.",
        "expected_output": {
            "project_name": "research",
            "summary": "A research folder layout.",
            "directories": ["data/raw", "docs"],
            "files": [],
        },
        "metadata": {"source": "synthetic_authored_for_lionai"},
    }
    source.write_text(json.dumps(row) + "\\n", encoding="utf-8")
    report = audit_dataset([source])
    assert report["passed"] is True
    assert report["tree_entries"] == 2


def test_audit_rejects_missing_parent_directories(tmp_path):
    source = tmp_path / "instruction_batch_repositories.jsonl"
    row = _instruction(files=[
        {"path": "missing/src/main.py", "kind": "file"},
    ])
    source.write_text(json.dumps(row) + "\n", encoding="utf-8")
    report = audit_dataset([source])
    assert report["passed"] is False
    assert any("missing parent directory" in error["error"] for error in report["errors"])
