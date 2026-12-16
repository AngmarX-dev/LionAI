import csv
import gzip
import json

import pytest

from lionai.data.repository_corpus import (
    normalise_repository_path,
    prepare_repository_corpus,
    split_for_group,
)


def _write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["project_id", "year", "project_name", "path", "kind"],
        )
        writer.writeheader()
        writer.writerows(rows)


def _row(project_id, year, name, path, kind="file"):
    return {
        "project_id": project_id,
        "year": year,
        "project_name": name,
        "path": path,
        "kind": kind,
    }


def test_path_normalization_and_rejection():
    assert normalise_repository_path(r"src\main.py") == ("src/main.py", None)
    assert normalise_repository_path("../secret") == (None, "invalid_segment")
    assert normalise_repository_path("/rooted") == (None, "absolute_path")
    assert normalise_repository_path("") == (None, "empty")


def test_same_project_name_snapshots_always_share_split(tmp_path):
    source = tmp_path / "input.csv"
    output = tmp_path / "out"
    _write_csv(
        source,
        [
            _row("2016-alpha", "2016", "Alpha", "README.md"),
            _row("2021-alpha", "2021", " alpha ", "src/main.py"),
            _row("2021-beta", "2021", "Beta", "main.go"),
        ],
    )

    report = prepare_repository_corpus(source, output)

    assert report["complete_dataset"] is True
    assert report["snapshots_written"] == 3
    assert sum(report["split_snapshots"].values()) == 3
    alpha_split = split_for_group("alpha")
    beta_split = split_for_group("beta")
    assert report["split_snapshots"][alpha_split] >= 2
    assert report["split_snapshots"][beta_split] >= 1

    records = []
    for split in ("train", "validation", "holdout"):
        with gzip.open(output / f"{split}.jsonl.gz", "rt", encoding="utf-8") as handle:
            records.extend(json.loads(line) for line in handle)
    alpha_records = [r for r in records if r["group_id"] == "alpha"]
    assert {r["year"] for r in alpha_records} == {"2016", "2021"}
    assert len({split_for_group(r["group_id"]) for r in alpha_records}) == 1


def test_normalizes_backslashes_and_skips_duplicate_paths(tmp_path):
    source = tmp_path / "input.csv"
    output = tmp_path / "out"
    _write_csv(
        source,
        [
            _row("p1", "2026", "Project", r"src\main.py"),
            _row("p1", "2026", "Project", "src/main.py"),
            _row("p1", "2026", "Project", "../unsafe.txt"),
        ],
    )

    report = prepare_repository_corpus(source, output)
    assert report["normalized_backslash_paths"] == 1
    assert report["duplicate_paths_skipped"] == 1
    assert report["rejected_paths"] == {"invalid_segment": 1}

    split = split_for_group("project")
    with gzip.open(output / f"{split}.jsonl.gz", "rt", encoding="utf-8") as handle:
        record = json.loads(next(handle))
    assert record["entries"] == [{"path": "src/main.py", "kind": "file"}]


def test_rejects_non_contiguous_project_id_and_does_not_publish(tmp_path):
    source = tmp_path / "input.csv"
    output = tmp_path / "out"
    _write_csv(
        source,
        [
            _row("p1", "2026", "One", "a"),
            _row("p2", "2026", "Two", "b"),
            _row("p1", "2026", "One", "c"),
        ],
    )

    with pytest.raises(ValueError, match="Non-contiguous"):
        prepare_repository_corpus(source, output)

    assert not (output / "train.jsonl.gz").exists()
    assert not list(output.glob("*.tmp"))


def test_empty_or_invalid_rows_fail_without_publishing(tmp_path):
    source = tmp_path / "input.csv"
    output = tmp_path / "out"
    _write_csv(source, [_row("p1", "2026", "Project", "")])

    with pytest.raises(ValueError, match="Empty required field"):
        prepare_repository_corpus(source, output)

    assert not list(output.glob("*.tmp"))


def test_snapshot_limit_creates_explicit_partial_smoke_dataset(tmp_path):
    source = tmp_path / "input.csv"
    output = tmp_path / "limited"
    _write_csv(
        source,
        [
            _row("p1", "2026", "One", "a"),
            _row("p1", "2026", "One", "b"),
            _row("p2", "2026", "Two", "c"),
            _row("p3", "2026", "Three", "d"),
        ],
    )

    report = prepare_repository_corpus(source, output, max_snapshots=1)

    assert report["complete_dataset"] is False
    assert report["snapshots_written"] == 1
    assert report["rows_read"] == 2
    assert report["max_snapshots"] == 1


def test_snapshot_limit_must_be_positive(tmp_path):
    source = tmp_path / "input.csv"
    _write_csv(source, [_row("p1", "2026", "One", "a")])
    with pytest.raises(ValueError, match="max_snapshots"):
        prepare_repository_corpus(source, tmp_path / "out", max_snapshots=0)
