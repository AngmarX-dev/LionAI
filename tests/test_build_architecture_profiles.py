import gzip
import json

from scripts.build_architecture_profiles import profile_tree, main


def sample_tree():
    return {
        "repository_id": "2026/sample",
        "family_id": "sample",
        "year": "2026",
        "split": "train",
        "entry_count": 8,
        "file_count": 5,
        "directory_count": 3,
        "top_level_directories": ["app", "tests"],
        "language_signals": {"python": 4, "javascript": 1},
        "paths": [
            "app",
            "app/routes",
            "app/routes/auth.py",
            "app/models",
            "app/models/user.py",
            "tests",
            "tests/test_auth.py",
            "Dockerfile",
        ],
    }


def test_profile_uses_evidence_and_preserves_split():
    profile = profile_tree(sample_tree())
    assert profile["split"] == "train"
    assert profile["repository_id"] == "2026/sample"
    assert "backend" in profile["features"]
    assert "authentication" in profile["features"]
    assert "testing" in profile["features"]
    assert "infrastructure" in profile["features"]
    assert profile["language_signals"] == ["javascript", "python"]
    assert profile["labeling"] == "weak_path_evidence"
    assert profile["feature_evidence"]["authentication"]


def test_profile_does_not_invent_features():
    row = sample_tree()
    row["paths"] = ["README.md", "LICENSE"]
    row["language_signals"] = {}
    profile = profile_tree(row)
    assert profile["features"] == {}
    assert profile["language_signals"] == []


def test_cli_streams_profiles_and_report(tmp_path, monkeypatch):
    trees = tmp_path / "trees.jsonl.gz"
    with gzip.open(trees, "wt", encoding="utf-8") as stream:
        stream.write(json.dumps(sample_tree()) + chr(10))
    output = tmp_path / "out"
    monkeypatch.setattr("sys.argv", [
        "build_architecture_profiles.py",
        "--trees", str(trees),
        "--output-dir", str(output),
    ])
    main()
    with gzip.open(output / "architecture_profiles.jsonl.gz", "rt", encoding="utf-8") as stream:
        profile = json.loads(stream.readline())
    report = json.loads((output / "architecture_profile_report.json").read_text())
    assert profile["repository_id"] == "2026/sample"
    assert report["profiles_written"] == 1
