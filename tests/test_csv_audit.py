import csv

import pytest

from lionai.data.csv_audit import audit_repository_csv, write_json_atomic


def _write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["project_id", "year", "project_name", "path", "kind"],
        )
        writer.writeheader()
        writer.writerows(rows)


def test_audit_counts_snapshots_years_kinds_and_samples(tmp_path):
    source = tmp_path / "trees.csv"
    _write_csv(
        source,
        [
            {"project_id": "2016-alpha", "year": "2016", "project_name": "Alpha",
             "path": "src/main.py", "kind": "file"},
            {"project_id": "2016-alpha", "year": "2016", "project_name": "Alpha",
             "path": "src", "kind": "directory"},
            {"project_id": "2021-alpha", "year": "2021", "project_name": "Alpha",
             "path": "README.md", "kind": "file"},
            {"project_id": "2021-beta", "year": "2021", "project_name": "Beta",
             "path": "app.js", "kind": "file"},
        ],
    )

    report = audit_repository_csv(source, sample_limit=2)

    assert report["counts"]["rows"] == 4
    assert report["counts"]["project_snapshots"] == 3
    assert report["counts"]["normalised_project_name_groups"] == 2
    assert report["counts"]["years"] == {"2016": 2, "2021": 2}
    assert report["counts"]["kinds"] == {"directory": 1, "file": 3}
    assert len(report["samples"]) == 2
    assert report["quality"]["non_contiguous_project_blocks"] == 0


def test_audit_reports_invalid_paths_and_missing_values(tmp_path):
    source = tmp_path / "bad.csv"
    _write_csv(
        source,
        [
            {"project_id": "p1", "year": "2026", "project_name": "P",
             "path": "../outside.txt", "kind": "file"},
            {"project_id": "p2", "year": "2026", "project_name": "P",
             "path": "", "kind": "directory"},
        ],
    )

    report = audit_repository_csv(source)

    assert report["quality"]["path_problems"] == {
        "empty": 1,
        "parent_traversal": 1,
    }
    assert report["quality"]["missing_values_by_column"]["path"] == 1


def test_audit_detects_non_contiguous_project_blocks(tmp_path):
    source = tmp_path / "unordered.csv"
    _write_csv(
        source,
        [
            {"project_id": "p1", "year": "2026", "project_name": "A",
             "path": "a", "kind": "file"},
            {"project_id": "p2", "year": "2026", "project_name": "B",
             "path": "b", "kind": "file"},
            {"project_id": "p1", "year": "2026", "project_name": "A",
             "path": "c", "kind": "file"},
        ],
    )

    report = audit_repository_csv(source)
    assert report["quality"]["non_contiguous_project_blocks"] == 1


def test_audit_rejects_missing_columns(tmp_path):
    source = tmp_path / "wrong.csv"
    source.write_text("project_id,path\np1,a.py\n", encoding="utf-8")

    with pytest.raises(ValueError, match="missing required columns"):
        audit_repository_csv(source)


def test_audit_rejects_missing_file_and_negative_sample_limit(tmp_path):
    with pytest.raises(FileNotFoundError):
        audit_repository_csv(tmp_path / "missing.csv")

    source = tmp_path / "ok.csv"
    _write_csv(
        source,
        [{"project_id": "p1", "year": "2026", "project_name": "P",
          "path": "a.py", "kind": "file"}],
    )
    with pytest.raises(ValueError, match="sample_limit"):
        audit_repository_csv(source, sample_limit=-1)


def test_write_json_atomic(tmp_path):
    destination = tmp_path / "nested" / "report.json"
    result = write_json_atomic({"ok": True}, destination)

    assert result == destination
    assert '"ok": true' in destination.read_text(encoding="utf-8")
    assert not destination.with_name(destination.name + ".tmp").exists()
