import json

import pytest

from lionai.tokenizer import load_split_texts, normalize_text


def test_nfkc_keeps_persian_zwnj():
    value = "می\u200cروم ﻙ"
    normalized = normalize_text(value)
    assert "\u200c" in normalized
    assert "ك" in normalized


def test_load_split_texts_uses_only_manifest_records(tmp_path):
    source = tmp_path / "instruction_batch_001.jsonl"
    record = {"id": "sample-1", "input": "یک برنامه بساز", "domain": "python"}
    source.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "evaluation_file_included": False,
        "records_manifest": [{
            "id": "sample-1", "source_file": source.name, "split": "train",
            "kind": "instruction", "language": "fa",
        }],
    }), encoding="utf-8")
    rows = load_split_texts(manifest, tmp_path, "train")
    assert rows[0]["text"] == "یک برنامه بساز"
    assert rows[0]["language"] == "fa"


def test_load_split_texts_rejects_manifest_with_evaluation(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "evaluation_file_included": True, "records_manifest": [],
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="exclude evaluation"):
        load_split_texts(manifest, tmp_path, "train")
