import json

import pytest

torch = pytest.importorskip("torch")

from lionai.token_store import MemmapTokenWindowDataset, build_token_store


class FakeTokenizer:
    def encode(self, text, out_type=int):
        if text.startswith("instruction"):
            return [10, 99, 20, 21]
        return [int(value) for value in text.split()]

    def eos_id(self):
        return 2

    def piece_to_id(self, piece):
        return 99 if piece == "<|assistant|>" else 0

    def unk_id(self):
        return 0

    def id_to_piece(self, token_id):
        return "<|assistant|>" if token_id == 99 else "<unk>"


def test_token_store_round_trip_preserves_record_boundaries(tmp_path):
    prefix = tmp_path / "train"
    rows = [
        {"id": "a", "kind": "pretraining", "text": "10 11 12"},
        {"id": "b", "kind": "pretraining", "text": "20 21 22"},
    ]
    metadata = build_token_store(rows, FakeTokenizer(), prefix)
    dataset = MemmapTokenWindowDataset(prefix, context_size=4, pad_id=0)

    assert metadata["records"] == 2
    assert metadata["tokens"] == 8
    assert len(dataset) == 2
    first = dataset[0]
    second = dataset[1]
    assert first[0][:3].tolist() == [10, 11, 12]
    assert first[1][:3].tolist() == [11, 12, 2]
    assert second[0][:3].tolist() == [20, 21, 22]
    assert second[1][:3].tolist() == [21, 22, 2]


def test_token_store_instruction_mask_only_supervises_assistant_target(tmp_path):
    prefix = tmp_path / "instruction"
    build_token_store(
        [{"id": "i1", "kind": "instruction", "text": "instruction sample"}],
        FakeTokenizer(),
        prefix,
    )
    dataset = MemmapTokenWindowDataset(prefix, context_size=8, pad_id=0)
    inputs, targets, mask = dataset[0]

    assert inputs[:4].tolist() == [10, 99, 20, 21]
    assert targets[:4].tolist() == [99, 20, 21, 2]
    assert mask.tolist() == [False, True, True, True, False, False, False, False]


def test_token_store_long_records_cover_each_supervised_target_once(tmp_path):
    prefix = tmp_path / "long"
    build_token_store(
        [{"id": "long", "kind": "pretraining", "text": "1 2 3 4 5 6 7"}],
        FakeTokenizer(),
        prefix,
    )
    dataset = MemmapTokenWindowDataset(prefix, context_size=3)
    assert len(dataset) == 3
    assert sum(int(mask.sum().item()) for _, _, mask in dataset) == 7


def test_token_store_rejects_corrupt_index_size(tmp_path):
    prefix = tmp_path / "corrupt"
    build_token_store(
        [{"id": "x", "kind": "pretraining", "text": "1 2 3"}],
        FakeTokenizer(),
        prefix,
    )
    prefix.with_suffix(".index").write_bytes(b"bad")
    with pytest.raises(ValueError, match="index file size"):
        MemmapTokenWindowDataset(prefix, context_size=4)


def test_token_store_rejects_empty_input_and_leaves_no_temporary_files(tmp_path):
    prefix = tmp_path / "empty"
    with pytest.raises(ValueError, match="no usable records"):
        build_token_store([], FakeTokenizer(), prefix)
    assert not list(tmp_path.glob("*.tmp"))



def test_token_store_keeps_window_metadata_compact_and_lazy(tmp_path):
    prefix = tmp_path / "compact"
    build_token_store(
        [{"id": "long", "kind": "pretraining", "text": " ".join(str(i) for i in range(1, 1001))}],
        FakeTokenizer(),
        prefix,
    )
    dataset = MemmapTokenWindowDataset(prefix, context_size=8)
    assert len(dataset) == 125
    assert not hasattr(dataset, "windows")
    assert len(dataset.window_prefix) == 2
    assert dataset[0][0][:3].tolist() == [1, 2, 3]
    assert dataset[-1][0][0].item() == 993


def test_token_store_lazy_windows_start_at_first_supervised_instruction_chunk(tmp_path):
    class LateAssistantTokenizer(FakeTokenizer):
        def encode(self, text, out_type=int):
            return [10, 11, 12, 13, 14, 15, 99, 20, 21]

    prefix = tmp_path / "late-assistant"
    build_token_store(
        [{"id": "late", "kind": "instruction", "text": "instruction with long prompt"}],
        LateAssistantTokenizer(),
        prefix,
    )
    dataset = MemmapTokenWindowDataset(prefix, context_size=3)
    assert len(dataset) == 1
    inputs, targets, mask = dataset[0]
    assert inputs[:3].tolist() == [99, 20, 21]
    assert targets[:3].tolist() == [20, 21, 2]
    assert mask[:3].tolist() == [True, True, True]
