import gzip
import json

from lionai.data.instruction_validation import validate_instruction_corpus


def _write_split(root, split, group, project):
    target = {
        "project_name": "NovaBackend",
        "summary": "Python web backend project structure.",
        "files": [
            {"path": "app/__init__.py", "kind": "file"},
            {"path": "app", "kind": "directory"},
        ],
    }
    record = {
        "prompt": "Create a Python backend project tree.",
        "target": json.dumps(target, separators=(",", ":")),
        "metadata": {
            "prompt_language": "en",
            "category_signal": "web_backend",
            "source_group_id": group,
            "source_project_id": project,
        },
    }
    with gzip.open(root / f"{split}.jsonl.gz", "wt", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def test_validates_schema_paths_and_disjoint_splits(tmp_path):
    for split, group, project in (
        ("train", "alpha", "2026:alpha.csv"),
        ("validation", "beta", "2026:beta.csv"),
        ("holdout", "gamma", "2026:gamma.csv"),
    ):
        _write_split(tmp_path, split, group, project)

    report = validate_instruction_corpus(tmp_path)

    assert report["valid"] is True
    assert report["leakage_free"] is True
    assert report["splits"]["train"]["counts"]["valid_examples"] == 1


def test_detects_repository_group_leakage(tmp_path):
    _write_split(tmp_path, "train", "same-repo", "2016:repo.csv")
    _write_split(tmp_path, "validation", "same-repo", "2026:repo.csv")
    _write_split(tmp_path, "holdout", "other-repo", "2026:other.csv")

    report = validate_instruction_corpus(tmp_path)

    assert report["valid"] is False
    assert report["leakage_free"] is False
    assert report["leakage_groups"]["train__validation"]["group_overlap_count"] == 1
