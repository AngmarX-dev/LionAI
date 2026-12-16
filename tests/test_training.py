import pytest

torch = pytest.importorskip("torch")

from lionai.training import TokenWindowDataset, masked_cross_entropy


def test_windows_never_join_separate_records():
    dataset = TokenWindowDataset([([10, 11, 12], 1), ([20, 21, 22], 1)], context_size=4)
    assert len(dataset) == 2
    first_inputs, first_targets, first_mask = dataset[0]
    second_inputs, second_targets, second_mask = dataset[1]
    assert first_inputs[:2].tolist() == [10, 11]
    assert first_targets[:2].tolist() == [11, 12]
    assert second_inputs[:2].tolist() == [20, 21]
    assert second_targets[:2].tolist() == [21, 22]
    assert first_mask[:2].all()
    assert second_mask[:2].all()


def test_instruction_mask_ignores_prompt_and_padding():
    dataset = TokenWindowDataset([([1, 2, 3, 4, 5], 3)], context_size=4, pad_id=0)
    assert len(dataset) == 1
    inputs, targets, mask = dataset[0]
    assert inputs.tolist() == [1, 2, 3, 4]
    assert targets.tolist() == [2, 3, 4, 5]
    # loss_start=3 means token_ids[3] is the first supervised target token.
    assert mask.tolist() == [False, False, True, True]


def test_long_records_are_split_without_losing_target_tokens():
    dataset = TokenWindowDataset([([1, 2, 3, 4, 5, 6, 7], 1)], context_size=3)
    assert len(dataset) == 2
    supervised = sum(int(mask.sum().item()) for _, _, mask in dataset)
    assert supervised == 6


def test_masked_cross_entropy_ignores_unselected_positions():
    logits = torch.tensor([[[8.0, 0.0], [0.0, 8.0]]])
    targets = torch.tensor([[0, 0]])
    mask = torch.tensor([[True, False]])
    loss = masked_cross_entropy(logits, targets, mask)
    assert float(loss.item()) < 0.001


def test_instruction_encoding_rejects_missing_dedicated_assistant_token():
    from lionai.training import encode_rows

    class MissingMarkerTokenizer:
        def piece_to_id(self, piece):
            return 0

        def unk_id(self):
            return 0

        def id_to_piece(self, token_id):
            return "<unk>"

    with pytest.raises(ValueError, match="dedicated user-defined token"):
        encode_rows([{"id": "sample-1", "kind": "instruction", "text": "<|user|> prompt <|assistant|> target"}], MissingMarkerTokenizer())
