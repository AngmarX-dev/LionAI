import csv
import gzip
import json

from lionai.data.raw_repository_corpus import prepare_raw_repository_corpus
from lionai.data.repository_corpus import split_for_group


def _write_repo(root, year, filename, rows):
    folder = root / year
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / filename
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerows(rows)
    return path


def test_reads_headerless_two_column_files_and_maps_kind_codes(tmp_path):
    raw = tmp_path / "raw"
    _write_repo(raw, "2021", "acme_demo.csv", [
        ("README.md", "f"),
        ("src", "d"),
        (r"src\\main.py", "f"),
    ])
    out = tmp_path / "out"

    report = prepare_raw_repository_corpus(raw, out)

    assert report["snapshots_written"] == 1
    assert report["entries_written"] == 3
    split = split_for_group("acme_demo")
    with gzip.open(out / f"{split}.jsonl.gz", "rt", encoding="utf-8") as handle:
        record = json.loads(next(handle))
    assert record["entries"] == [
        {"path": "README.md", "kind": "file"},
        {"path": "src", "kind": "directory"},
        {"path": "src/main.py", "kind": "file"},
    ]


def test_same_repository_snapshots_across_years_do_not_leak(tmp_path):
    raw = tmp_path / "raw"
    _write_repo(raw, "2016", "acme_demo.csv", [("README.md", "f")])
    _write_repo(raw, "2026", "acme_demo.csv", [("src/main.py", "f")])
    out = tmp_path / "out"

    report = prepare_raw_repository_corpus(raw, out)

    assert report["snapshots_written"] == 2
    assert report["split_snapshots"][split_for_group("acme_demo")] == 2
    for split in ("train", "validation", "holdout"):
        with gzip.open(out / f"{split}.jsonl.gz", "rt", encoding="utf-8") as handle:
            records = [json.loads(line) for line in handle]
        if records:
            assert {r["group_id"] for r in records} == {"acme_demo"}


def test_deduplicates_paths_and_rejects_unsafe_paths(tmp_path):
    raw = tmp_path / "raw"
    _write_repo(raw, "2026", "owner_project.csv", [
        ("src/main.py", "f"),
        (r"src\\main.py", "f"),
        ("../outside.txt", "f"),
    ])
    out = tmp_path / "out"

    report = prepare_raw_repository_corpus(raw, out)

    assert report["duplicate_paths"] == 1
    assert report["rejected_paths"] == {"invalid_segment": 1}
    assert report["entries_written"] == 1


def test_empty_source_is_rejected(tmp_path):
    raw = tmp_path / "raw"
    (raw / "2026").mkdir(parents=True)
    try:
        prepare_raw_repository_corpus(raw, tmp_path / "out")
    except ValueError as exc:
        assert "No year/repository CSV files" in str(exc)
    else:
        raise AssertionError("Expected empty source directory to fail")
