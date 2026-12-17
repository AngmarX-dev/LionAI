import gzip
import json

import pytest

from lionai.data.curated_instruction_dataset import build_curated_dataset


def _seed(seed_id, split="train"):
    return {
        "id": seed_id,
        "split": split,
        "category": "web_backend",
        "technology": "Flask",
        "fa": ["یک API ساده بساز."],
        "en": ["Create a simple API."],
        "name": "ApiHarbor",
        "summary": "A simple API project.",
        "paths": ["app", "app/main.py", "tests", "tests/test_main.py", "pyproject.toml"],
    }


def test_curated_builder_writes_bilingual_examples_without_split_leakage(tmp_path):
    seeds = tmp_path / "seeds.jsonl"
    splits = ("train", "train", "validation", "holdout")
    seeds.write_text("\n".join(json.dumps(_seed(f"seed{i}", split))
                                for i, split in enumerate(splits))
                     + "\n", encoding="utf-8")
    output = tmp_path / "out"
    report = build_curated_dataset(seeds, output)
    assert report["seed_projects"] == 4
    assert report["examples_per_split"] == {"train": 4, "validation": 2, "holdout": 2}
    assert report["project_counts_by_category"] == {"web_backend": 4}
    assert report["project_counts_by_primary_language"] == {"Python": 4}
    assert report["project_counts_by_technology"] == {"Flask": 4}
    assert report["unique_tree_fingerprints"] == 1
    assert report["duplicate_tree_groups"] == [["seed0", "seed1", "seed2", "seed3"]]
    for split in ("train", "validation", "holdout"):
        with gzip.open(output / f"{split}.jsonl.gz", "rt", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        assert len(rows) == report["examples_per_split"][split]
        assert {row["metadata"]["prompt_language"] for row in rows} == {"fa", "en"}
        assert {row["metadata"]["primary_language"] for row in rows} == {"Python"}
        assert all(json.loads(row["target"])["files"] for row in rows)


def test_curated_builder_rejects_duplicate_seed_ids(tmp_path):
    seeds = tmp_path / "seeds.jsonl"
    seed = _seed("same")
    seeds.write_text("\n".join(json.dumps(item) for item in (seed, _seed("validation", "validation"), _seed("holdout", "holdout"), seed)) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate seed id"):
        build_curated_dataset(seeds, tmp_path / "out")

def test_expanded_technology_language_mapping_is_not_unknown():
    from lionai.data.curated_instruction_dataset import TECHNOLOGY_LANGUAGES

    expected = {
        "Electron TypeScript": "TypeScript",
        "ASP.NET Core C#": "C#",
        "Ruby on Rails": "Ruby",
        "Swift SwiftUI": "Swift",
        "Terraform HCL": "HCL",
        "Symfony PHP": "PHP",
        "Python Apache Airflow": "Python",
    }
    for technology, language in expected.items():
        assert TECHNOLOGY_LANGUAGES[technology] == language


def test_builder_rejects_file_used_as_parent(tmp_path):
    seeds = tmp_path / "seeds.jsonl"
    seed = _seed("invalid-parent")
    seed["paths"] = ["app.py", "app.py/module.py"]
    seeds.write_text(json.dumps(seed) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="file used as parent|file has descendants"):
        build_curated_dataset(seeds, tmp_path / "out")

