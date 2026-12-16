import json

from lionai.training import _open_or_build_token_store, _training_fingerprint


class TinyTokenizer:
    def encode(self, text, out_type=int):
        return [int(value) for value in text.split()]

    def eos_id(self):
        return 2

    def pad_id(self):
        return 0


def _write_fixture(tmp_path, text="10 11 12"):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    source = data_dir / "pretraining_batch_001.jsonl"
    source.write_text(
        json.dumps({"id": "record-1", "text": text, "domain": "fixture"}) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "format_version": 3,
        "evaluation_file_included": False,
        "records_manifest": [{
            "id": "record-1",
            "kind": "pretraining",
            "language": "python",
            "domain": "fixture",
            "source_file": source.name,
            "group": "fixture-group",
            "split": "train",
        }],
    }
    manifest_path = tmp_path / "split_manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    tokenizer_path = tmp_path / "tokenizer.model"
    tokenizer_path.write_bytes(b"fixture-tokenizer-v1")
    return manifest_path, data_dir, tokenizer_path


def test_training_fingerprint_changes_when_source_or_tokenizer_changes(tmp_path):
    manifest, data_dir, tokenizer = _write_fixture(tmp_path)
    first = _training_fingerprint(manifest, data_dir, tokenizer)

    (data_dir / "pretraining_batch_001.jsonl").write_text(
        json.dumps({"id": "record-1", "text": "20 21 22", "domain": "fixture"}) + "\n",
        encoding="utf-8",
    )
    second = _training_fingerprint(manifest, data_dir, tokenizer)
    assert first != second

    tokenizer.write_bytes(b"fixture-tokenizer-v2")
    third = _training_fingerprint(manifest, data_dir, tokenizer)
    assert second != third


def test_token_cache_is_content_addressed_and_rebuilt_for_changed_data(tmp_path):
    manifest, data_dir, tokenizer = _write_fixture(tmp_path)
    fingerprint1 = _training_fingerprint(manifest, data_dir, tokenizer)
    cache_dir = tmp_path / "output" / "token_cache"

    first_data, first_meta = _open_or_build_token_store(
        "train", manifest, data_dir, cache_dir, TinyTokenizer(), fingerprint1, 4
    )
    assert first_meta["cache_key"] == fingerprint1
    assert first_data[0][0][:3].tolist() == [10, 11, 12]
    assert first_data.supervised_tokens == 3

    (data_dir / "pretraining_batch_001.jsonl").write_text(
        json.dumps({"id": "record-1", "text": "20 21 22", "domain": "fixture"}) + "\n",
        encoding="utf-8",
    )
    fingerprint2 = _training_fingerprint(manifest, data_dir, tokenizer)
    second_data, second_meta = _open_or_build_token_store(
        "train", manifest, data_dir, cache_dir, TinyTokenizer(), fingerprint2, 4
    )
    assert fingerprint1 != fingerprint2
    assert second_meta["cache_key"] == fingerprint2
    assert second_data[0][0][:3].tolist() == [20, 21, 22]
    assert first_data[0][0][:3].tolist() == [10, 11, 12]
