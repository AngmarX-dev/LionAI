import json
import pytest

from lionai.data_split import assign_split, build_manifest


def test_group_assignment_is_deterministic():
    assert assign_split("instruction\0fa\0web", 0.8, 0.1) == assign_split(
        "instruction\0fa\0web", 0.8, 0.1
    )


def test_manifest_keeps_same_domain_group_together(tmp_path):
    source = tmp_path / "instruction_batch_001.jsonl"
    rows = [
        {"id": "a", "language": "fa", "domain": "web", "input": "build web app"},
        {"id": "b", "language": "fa", "domain": "web", "input": "build another web app"},
        {"id": "c", "language": "en", "domain": "game", "input": "build game"},
    ]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    manifest = build_manifest([source])
    web = [row for row in manifest["records_manifest"] if row["domain"] == "web"]
    assert len({row["split"] for row in web}) == 1
    assert manifest["evaluation_file_included"] is False
    assert manifest["records"] == 3


def test_external_rows_split_by_source_repository(tmp_path):
    source = tmp_path / "instruction_batch_jetbrains.jsonl"
    rows = [
        {"id": "repo-a", "language": "en", "domain": "jetbrains-py",
         "source_group": "owner/repo-a", "input": "make project alpha"},
        {"id": "repo-b", "language": "en", "domain": "jetbrains-py",
         "source_group": "owner/repo-b", "input": "make project beta"},
    ]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    manifest = build_manifest([source])
    groups = {row["id"]: row["group"] for row in manifest["records_manifest"]}
    assert groups["repo-a"] != groups["repo-b"]


def test_same_source_group_stays_together_even_with_different_prompts(tmp_path):
    source = tmp_path / "instruction_batch_001.jsonl"
    rows = [
        {"id": "a", "language": "en", "domain": "repo", "source_group": "owner/repo",
         "input": "Create a notes application"},
        {"id": "b", "language": "en", "domain": "repo", "source_group": "owner/repo",
         "input": "Create a calendar application"},
    ]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    manifest = build_manifest([source])
    assert len({row["group"] for row in manifest["records_manifest"]}) == 1


def test_identical_prompt_from_different_repositories_stays_together(tmp_path):
    source = tmp_path / "instruction_batch_001.jsonl"
    rows = [
        {"id": "wan21", "language": "python", "domain": "repository-structure",
         "source_group": "wan-video/wan2.1@main",
         "input": "Create a project scaffold for: Wan: Open and Advanced Large-Scale Video Generative Models. Choose a descriptive project name."},
        {"id": "wan22", "language": "python", "domain": "repository-structure",
         "source_group": "wan-video/wan2.2@main",
         "input": "Create a project scaffold for: Wan: Open and Advanced Large-Scale Video Generative Models. Choose a descriptive project name."},
    ]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    manifest = build_manifest([source])
    records = manifest["records_manifest"]
    assert records[0]["group"] == records[1]["group"]
    assert records[0]["split"] == records[1]["split"]


def test_manifest_rejects_duplicate_ids(tmp_path):
    source = tmp_path / "pretraining_batch_001.jsonl"
    row = {"id": "dup", "domain": "systems", "text": "A text."}
    source.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate id"):
        build_manifest([source])


def test_manifest_rejects_invalid_ratios():
    with pytest.raises(ValueError):
        build_manifest([], train=0.9, validation=0.1)


def test_repository_tree_corpus_is_discovered_and_grouped(tmp_path):
    from lionai.data_split import discover_files

    source = tmp_path / "repository_trees.jsonl"
    rows = [
        {"id": "repo-a-0", "kind": "pretraining", "domain": "repository-structure",
         "language": "repository-tree", "source_group": "repository:repo-a",
         "text": "Project: repo-a\\nFILE\\tREADME.md"},
        {"id": "repo-a-1", "kind": "pretraining", "domain": "repository-structure",
         "language": "repository-tree", "source_group": "repository:repo-a",
         "text": "Project: repo-a\\nFILE\\tmain.py"},
        {"id": "repo-b-0", "kind": "pretraining", "domain": "repository-structure",
         "language": "repository-tree", "source_group": "repository:repo-b",
         "text": "Project: repo-b\\nFILE\\tapp.py"},
    ]
    source.write_text("".join(json.dumps(row) + "\\n" for row in rows), encoding="utf-8")
    assert source in discover_files(tmp_path)
    manifest = build_manifest([source])
    records = manifest["records_manifest"]
    group_a = [row for row in records if row["id"].startswith("repo-a")]
    assert len({row["group"] for row in group_a}) == 1
    assert len({row["split"] for row in group_a}) == 1
    assert records[0]["kind"] == "pretraining"
    assert manifest["evaluation_file_included"] is False
