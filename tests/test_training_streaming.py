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


def test_end_to_end_training_uses_disk_backed_cache(tmp_path):
    import pytest

    spm = pytest.importorskip("sentencepiece")
    from lionai.training import train_scratch_model

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    source = data_dir / "pretraining_batch_001.jsonl"
    rows = []
    for index in range(6):
        rows.append({
            "id": f"record-{index}",
            "text": ("project folder source module package file " * 8) + f" item{index}",
            "domain": "fixture",
        })
    source.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )
    manifest = {
        "format_version": 3,
        "evaluation_file_included": False,
        "records_manifest": [
            {
                "id": row["id"],
                "kind": "pretraining",
                "language": "python",
                "domain": "fixture",
                "source_file": source.name,
                "group": f"group-{index}",
                "split": "train" if index < 4 else "validation",
            }
            for index, row in enumerate(rows)
        ],
    }
    manifest_path = tmp_path / "split_manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    tokenizer_corpus = tmp_path / "tokenizer-corpus.txt"
    tokenizer_corpus.write_text(
        "\n".join(row["text"] for row in rows),
        encoding="utf-8",
    )
    tokenizer_prefix = tmp_path / "tiny-tokenizer"
    spm.SentencePieceTrainer.train(
        input=str(tokenizer_corpus),
        model_prefix=str(tokenizer_prefix),
        model_type="bpe",
        vocab_size=48,
        character_coverage=1.0,
        hard_vocab_limit=False,
        pad_id=0,
        bos_id=1,
        eos_id=2,
        unk_id=3,
        user_defined_symbols=["<|user|>", "<|assistant|>", "<|project|>"],
        shuffle_input_sentence=False,
        num_threads=1,
    )

    output_dir = tmp_path / "training-output"
    report = train_scratch_model(
        tokenizer_prefix.with_suffix(".model"),
        manifest_path,
        data_dir,
        output_dir,
        epochs=1,
        batch_size=1,
        learning_rate=1e-4,
        context_size=8,
        d_model=8,
        n_heads=1,
        n_layers=1,
        seed=7,
        num_threads=1,
        max_steps=1,
        device="cpu",
        patience=1,
        checkpoint_every_steps=1,
    )

    assert report["optimizer_steps"] == 1
    assert report["tokenization_streamed"] is True
    assert report["token_windows_materialized_in_ram"] is False
    assert report["holdout_used"] is False
    assert (output_dir / "checkpoint-last.pt").is_file()
    assert (output_dir / "checkpoint-best.pt").is_file()
    cache_files = list((output_dir / "token_cache").glob("*.tokens"))
    assert len(cache_files) == 2


def test_block_shuffle_sampler_is_deterministic_complete_and_bounded():
    from lionai.training import BlockShuffleSampler

    class IndexDataset:
        def __len__(self):
            return 25003

    dataset = IndexDataset()
    first = list(BlockShuffleSampler(dataset, block_size=257, seed=123))
    second = list(BlockShuffleSampler(dataset, block_size=257, seed=123))
    third = list(BlockShuffleSampler(dataset, block_size=257, seed=124))

    assert first == second
    assert first != third
    assert len(first) == len(dataset)
    assert sorted(first) == list(range(len(dataset)))
