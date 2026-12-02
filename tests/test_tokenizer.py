import json
import pytest
from lionai.tokenizer import load_split_texts, normalize_text


def test_nfkc_keeps_persian_zwnj():
    value = "می\u200cروم ﻙ"
    normalized = normalize_text(value)
    assert "\u200c" in normalized
    assert "ك" in normalized


def test_load_split_texts_includes_instruction_target(tmp_path):
    source = tmp_path / "instruction_batch_001.jsonl"
    record = {
        "id": "sample-1", "input": "یک برنامه بساز", "domain": "python",
        "expected_output": {
            "project_name": "sample-app",
            "directories": ["src"],
            "files": ["src/main.py"],
        },
    }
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
    assert "<|user|>" in rows[0]["text"]
    assert "<|assistant|>" in rows[0]["text"]
    assert '"project_name": "sample-app"' in rows[0]["text"]
    assert rows[0]["language"] == "fa"


def test_load_split_texts_rejects_missing_instruction_target(tmp_path):
    source = tmp_path / "instruction_batch_001.jsonl"
    source.write_text(json.dumps({"id": "sample-1", "input": "build it"}) + "\n", encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "evaluation_file_included": False,
        "records_manifest": [{
            "id": "sample-1", "source_file": source.name, "split": "train",
            "kind": "instruction", "language": "en",
        }],
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="expected_output"):
        load_split_texts(manifest, tmp_path, "train")


def test_load_split_texts_rejects_manifest_with_evaluation(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "evaluation_file_included": True, "records_manifest": [],
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="exclude evaluation"):
        load_split_texts(manifest, tmp_path, "train")


def test_sentencepiece_vocab_retries_when_alphabet_is_too_large():
    from lionai.tokenizer import _train_sentencepiece_with_vocab_fallback

    class FakeTrainer:
        calls = []

        @classmethod
        def train(cls, **kwargs):
            cls.calls.append(kwargs["vocab_size"])
            if kwargs["vocab_size"] < 731:
                raise RuntimeError("Vocabulary size is smaller than required_chars. 512 vs 731")
    class FakeSentencePiece:
        SentencePieceTrainer = FakeTrainer

    requested, effective = _train_sentencepiece_with_vocab_fallback(
        FakeSentencePiece, {"vocab_size": 512}
    )
    assert requested == 512
    assert effective >= 795
    assert FakeTrainer.calls == [512, effective]


def test_normalize_instruction_output_converts_legacy_path_lists():
    from lionai.tokenizer import normalize_instruction_output

    normalized = normalize_instruction_output({
        "project_name": "research",
        "summary": "Research folders",
        "directories": ["docs", "data/raw"],
        "files": ["README.md"],
    })
    assert normalized == {
        "project_name": "research",
        "summary": "Research folders",
        "files": [
            {"path": "data", "kind": "directory"},
            {"path": "data/raw", "kind": "directory"},
            {"path": "docs", "kind": "directory"},
            {"path": "README.md", "kind": "file"},
        ],
    }
