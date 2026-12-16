import gzip
import json

import pytest

from lionai.data.repository_analysis import (
    analyze_repository_corpus,
    classify_repository,
)


def test_classifies_common_stack_and_architecture_signals():
    entries = [
        {"path": "manage.py", "kind": "file"},
        {"path": "config/settings.py", "kind": "file"},
        {"path": "app/routes/users.py", "kind": "file"},
        {"path": "templates/base.html", "kind": "file"},
        {"path": "tests/test_users.py", "kind": "file"},
        {"path": "requirements.txt", "kind": "file"},
    ]
    result = classify_repository(entries)

    assert "Python" in result["languages"]
    assert "Django" in result["frameworks"]
    assert "web_backend" in result["categories"]
    assert {"app", "routes", "templates", "tests"} <= set(
        result["architecture_patterns"]
    )


def test_classification_is_multi_label_and_deterministic():
    entries = [
        {"path": "package.json", "kind": "file"},
        {"path": "src/main.tsx", "kind": "file"},
        {"path": "next.config.ts", "kind": "file"},
        {"path": "android/app/src/main/AndroidManifest.xml", "kind": "file"},
        {"path": "Cargo.toml", "kind": "file"},
        {"path": "src/main.rs", "kind": "file"},
    ]
    first = classify_repository(entries)
    second = classify_repository(entries)
    assert first == second
    assert {"TypeScript", "Rust"} <= set(first["languages"])
    assert {"Next.js", "Android"} <= set(first["frameworks"])
    assert "Rust/Cargo" in first["toolchains"]
    assert {"web_application", "mobile_application", "systems_or_cli"} <= set(
        first["categories"]
    )


def test_flask_path_clue_is_explicitly_weak():
    result = classify_repository([
        {"path": "app.py", "kind": "file"},
        {"path": "wsgi.py", "kind": "file"},
    ])
    assert result["frameworks"] == ["Flask-like (weak path clue)"]


def test_analyzer_aggregates_projects_and_extensions(tmp_path):
    root = tmp_path / "corpus"
    root.mkdir()
    records = {
        "train": [
            {"project_id": "1", "entries": [
                {"path": "manage.py", "kind": "file"},
                {"path": "app/main.py", "kind": "file"},
                {"path": "assets/images", "kind": "directory"},
            ]},
        ],
        "validation": [
            {"project_id": "2", "entries": [
                {"path": "Cargo.toml", "kind": "file"},
                {"path": "src/main.rs", "kind": "file"},
            ]},
        ],
        "holdout": [],
    }
    for split, rows in records.items():
        with gzip.open(root / f"{split}.jsonl.gz", "wt", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")

    report = analyze_repository_corpus(root)
    assert report["splits"]["train"]["projects"] == 1
    assert report["splits"]["validation"]["entries"] == 2
    assert report["language_projects"]["Python"] == 1
    assert report["language_projects"]["Rust"] == 1
    assert report["framework_candidate_projects"]["Django"] == 1
    assert report["toolchain_candidate_projects"]["Rust/Cargo"] == 1
    assert report["file_extensions"][".py"] == 2
    assert "[no extension]" not in report["file_extensions"] or report["file_extensions"]["[no extension]"] == 2


def test_analyzer_rejects_malformed_records(tmp_path):
    root = tmp_path / "corpus"
    root.mkdir()
    for split in ("train", "validation", "holdout"):
        with gzip.open(root / f"{split}.jsonl.gz", "wt", encoding="utf-8") as handle:
            if split == "train":
                handle.write("{bad json}\n")
    with pytest.raises(ValueError, match="Invalid record"):
        analyze_repository_corpus(root)
