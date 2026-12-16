from __future__ import annotations

import gzip
import json

import pytest

from lionai.data.instruction_dataset import build_instruction_dataset


def _write_split(root, split, records):
    path = root / f"{split}.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


def _django_record(project_id="p1"):
    return {
        "project_id": project_id,
        "project_name": "some-source-project",
        "group_id": project_id,
        "year": "2026",
        "entries": [
            {"path": "manage.py", "kind": "file"},
            {"path": "config/settings.py", "kind": "file"},
            {"path": "app/views.py", "kind": "file"},
            {"path": "app/models.py", "kind": "file"},
            {"path": "templates/base.html", "kind": "file"},
            {"path": "tests/test_views.py", "kind": "file"},
        ],
    }


def test_builds_persian_and_english_examples_in_source_split(tmp_path):
    source = tmp_path / "source"
    output = tmp_path / "output"
    source.mkdir()
    _write_split(source, "train", [_django_record()])
    _write_split(source, "validation", [])
    _write_split(source, "holdout", [])

    report = build_instruction_dataset(source, output)

    assert report["total_accepted_projects"] == 1
    assert report["total_examples"] == 2
    assert report["examples"] == {"train": 2}
    with gzip.open(output / "train.jsonl.gz", "rt", encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    assert {row["metadata"]["prompt_language"] for row in rows} == {"fa", "en"}
    assert all("Django" in row["target"] for row in rows)
    targets = [json.loads(row["target"]) for row in rows]
    assert targets[0]["project_name"] == targets[1]["project_name"]
    assert len(targets[0]["files"]) == 6
    assert all("some-source-project" not in row["target"] for row in rows)


def test_skips_oversized_trees_without_truncating(tmp_path):
    source = tmp_path / "source"
    output = tmp_path / "output"
    source.mkdir()
    record = _django_record()
    record["entries"] = record["entries"] + [
        {"path": f"extra/file_{i}.py", "kind": "file"} for i in range(10)
    ]
    _write_split(source, "train", [record])
    _write_split(source, "validation", [])
    _write_split(source, "holdout", [])

    report = build_instruction_dataset(source, output, max_entries=10)

    assert report["total_examples"] == 0
    assert report["skipped"] == {"too_many_entries": 1}


def test_skips_invalid_tree(tmp_path):
    source = tmp_path / "source"
    output = tmp_path / "output"
    source.mkdir()
    record = _django_record()
    record["entries"][0]["path"] = "../unsafe.py"
    _write_split(source, "train", [record])
    _write_split(source, "validation", [])
    _write_split(source, "holdout", [])

    report = build_instruction_dataset(source, output)

    assert report["total_examples"] == 0
    assert report["skipped"] == {"invalid_tree": 1}


@pytest.mark.parametrize(
    "min_entries,max_entries",
    [(0, 10), (5, 4)],
)
def test_rejects_invalid_entry_limits(tmp_path, min_entries, max_entries):
    with pytest.raises(ValueError):
        build_instruction_dataset(
            tmp_path / "missing",
            tmp_path / "output",
            min_entries=min_entries,
            max_entries=max_entries,
        )


def test_deduplicates_unchanged_snapshots_within_repository_group(tmp_path):
    source = tmp_path / "source"
    output = tmp_path / "output"
    source.mkdir()
    first = _django_record("2016:repo")
    first["group_id"] = "same-repository"
    second = _django_record("2026:repo")
    second["group_id"] = "same-repository"
    second["year"] = "2026"
    _write_split(source, "train", [first, second])
    _write_split(source, "validation", [])
    _write_split(source, "holdout", [])

    report = build_instruction_dataset(source, output)

    assert report["total_accepted_projects"] == 1
    assert report["total_examples"] == 2
    assert report["skipped"] == {"identical_tree_snapshot": 1}
    with gzip.open(output / "train.jsonl.gz", "rt", encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    assert {row["metadata"]["source_group_id"] for row in rows} == {"same-repository"}
