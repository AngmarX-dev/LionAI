import gzip
import json
from pathlib import Path

from scripts.prepare_lfm25_inputs import make_example

def test_make_example_preserves_repository_and_weak_label():
    tree = {
        "repository_id": "2026/repo-a",
        "family_id": "repo-a",
        "year": "2026",
        "split": "train",
        "entry_count": 2,
        "file_count": 1,
        "directory_count": 1,
        "top_level_directories": ["src"],
        "language_signals": {"python": 1},
        "paths": ["src", "src/main.py"],
    }
    profile = {
        "repository_id": "2026/repo-a",
        "family_id": "repo-a",
        "year": "2026",
        "split": "train",
        "features": {"backend": 0.25},
        "feature_evidence": {"backend": ["path:src"]},
        "language_signals": ["python"],
        "file_count": 1,
        "directory_count": 1,
        "top_level_directories": ["src"],
    }
    row = make_example(tree, profile)
    assert row["id"] == "2026/repo-a"
    assert row["split"] == "train"
    assert row["metadata"]["supervision"] == "weak_path_evidence"
    assert row["metadata"]["context_policy"] == "fresh_context_per_repository"
    assert row["metadata"]["context_reset_after"] is True
    assert json.loads(row["messages"][1]["content"])["paths"] == tree["paths"]
    assert json.loads(row["messages"][2]["content"])["architecture_features"] == {"backend": 0.25}
