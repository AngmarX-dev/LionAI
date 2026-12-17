import gzip
import json

import pytest

from lionai.data.dataset_mixer import build_mixed_dataset


def _write(root, split, rows):
    root.mkdir(parents=True, exist_ok=True)
    with gzip.open(root / f"{split}.jsonl.gz", "wt", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def _row(source, index, group=None):
    return {
        "prompt": f"prompt {source} {index}",
        "target": json.dumps({"project_name": f"Project{source}{index}", "summary": "x",
                              "files": [{"path": "src/main.py", "kind": "file"}]}),
        "metadata": {
            "source_group_id": group or f"{source}-{index}",
            "source_project_id": f"{source}-{index}",
            "category_signal": "software_project",
            "primary_language": "Python",
            "prompt_language": "en",
        },
    }


def test_mixer_keeps_curated_and_caps_weak_rows(tmp_path):
    curated, weak, output = tmp_path / "curated", tmp_path / "weak", tmp_path / "out"
    for split, offset in (("train", 0), ("validation", 100), ("holdout", 200)):
        _write(curated, split, [_row("curated", i + offset) for i in range(2)])
        _write(weak, split, [_row("weak", i + offset) for i in range(10)])
    report = build_mixed_dataset(curated, weak, output, weak_per_curated=3)
    assert report["splits"]["train"]["curated_examples"] == 2
    assert report["splits"]["train"]["weak_examples"] == 10
    assert report["splits"]["train"]["effective_curated_sampling_share"] == 0.25
    assert report["splits"]["train"]["weak_sampling_weight_per_example"] == 0.6
    with gzip.open(output / "train.jsonl.gz", "rt", encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    assert len(rows) == 12
    weak_weights = [row["metadata"]["sampling_weight"] for row in rows
                    if row["metadata"]["dataset_source"] == "weak"]
    assert all(weight == 0.6 for weight in weak_weights)
    assert {row["metadata"]["dataset_source"] for row in rows} == {"curated", "weak"}


def test_mixer_rejects_cross_split_group_leakage(tmp_path):
    curated, weak, output = tmp_path / "curated", tmp_path / "weak", tmp_path / "out"
    _write(curated, "train", [_row("curated", 1, "same-group")])
    _write(curated, "validation", [_row("curated", 2, "same-group")])
    _write(curated, "holdout", [_row("curated", 3)])
    for split in ("train", "validation", "holdout"):
        _write(weak, split, [_row("weak", 1)])
    with pytest.raises(ValueError, match="Cross-split group leakage"):
        build_mixed_dataset(curated, weak, output)


def test_mixer_rejects_negative_ratio(tmp_path):
    with pytest.raises(ValueError, match="weak_per_curated"):
        build_mixed_dataset(tmp_path, tmp_path, tmp_path / "out", weak_per_curated=-1)


def test_mixer_is_deterministic_and_supports_curated_only(tmp_path):
    curated, weak = tmp_path / "curated", tmp_path / "weak"
    for split, offset in (("train", 0), ("validation", 100), ("holdout", 200)):
        _write(curated, split, [_row("curated", 1 + offset)])
        _write(weak, split, [_row("weak", 1 + offset), _row("weak", 2 + offset)])
    first, second = tmp_path / "first", tmp_path / "second"
    build_mixed_dataset(curated, weak, first, weak_per_curated=0, seed=7)
    build_mixed_dataset(curated, weak, second, weak_per_curated=0, seed=7)
    with gzip.open(first / "train.jsonl.gz", "rt", encoding="utf-8") as handle:
        a = handle.read()
    with gzip.open(second / "train.jsonl.gz", "rt", encoding="utf-8") as handle:
        b = handle.read()
    assert a == b
    rows = [json.loads(line) for line in a.splitlines()]
    assert len(rows) == 3
    assert sum(row["metadata"]["sampling_weight"] for row in rows
               if row["metadata"]["dataset_source"] == "weak") == 0
    assert all(row["metadata"]["sampling_weight"] == 1.0
               for row in rows if row["metadata"]["dataset_source"] == "curated")
