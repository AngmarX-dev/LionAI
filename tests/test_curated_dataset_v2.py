from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from lionai.data_split import build_manifest

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "build_curated_dataset_v2.py"
SPEC = importlib.util.spec_from_file_location("build_curated_dataset_v2", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
BUILDER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BUILDER)
build_records = BUILDER.build_records


def test_curated_v2_has_grouped_task_aligned_examples(tmp_path):
    records = build_records()
    assert len(records) == 156
    assert len({row["id"] for row in records}) == 156
    assert len({row["source_group"] for row in records}) == 39
    assert all(row["metadata"]["task_aligned"] for row in records)

    grouped = {}
    for row in records:
        grouped.setdefault(row["source_group"], []).append(row)
    assert all(len(group) == 4 for group in grouped.values())
    assert all(
        len({json.dumps(row["expected_output"], sort_keys=True) for row in group}) == 1
        for group in grouped.values()
    )


def test_curated_v2_trees_have_explicit_directory_parents():
    for row in build_records():
        entries = {item["path"]: item["kind"] for item in row["expected_output"]["files"]}
        assert len(entries) == len(row["expected_output"]["files"])
        for path in entries:
            parts = path.split("/")
            for depth in range(1, len(parts)):
                parent = "/".join(parts[:depth])
                assert entries.get(parent) == "directory", (row["id"], path, parent)


def test_manifest_can_be_built_from_only_the_curated_file(tmp_path):
    source = tmp_path / "instruction_batch_curated_v2.jsonl"
    source.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in build_records()),
        encoding="utf-8",
    )
    manifest = build_manifest(files=[source])
    assert manifest["records"] == 156
    assert manifest["group_count"] == 39
    assert manifest["evaluation_file_included"] is False
    by_group = {}
    for row in manifest["records_manifest"]:
        by_group.setdefault(row["group"], set()).add(row["split"])
    assert all(len(splits) == 1 for splits in by_group.values())
