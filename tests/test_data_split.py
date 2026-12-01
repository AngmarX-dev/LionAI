import json
import pytest
from lionai.data_split import assign_split, build_manifest


def test_group_assignment_is_deterministic():
    assert assign_split("instruction\\0fa\\0web", 0.8, 0.1) == assign_split("instruction\\0fa\\0web", 0.8, 0.1)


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
         "source_group": "owner/repo-a", "input": "make project"},
        {"id": "repo-b", "language": "en", "domain": "jetbrains-py",
         "source_group": "owner/repo-b", "input": "make another project"},
    ]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    manifest = build_manifest([source])
    groups = {row["id"]: row["group"] for row in manifest["records_manifest"]}
    assert groups["repo-a"] != groups["repo-b"]


def test_manifest_rejects_duplicate_ids(tmp_path):
    source = tmp_path / "pretraining_batch_001.jsonl"
    row = {"id": "dup", "domain": "systems", "text": "A text."}
    source.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate id"):
        build_manifest([source])


def test_manifest_rejects_invalid_ratios():
    with pytest.raises(ValueError):
        build_manifest([], train=0.9, validation=0.1)
