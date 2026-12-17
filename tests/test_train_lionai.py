import torch

from scripts.train_lionai import EdgeCompatibilityModel, encode_path


def test_encoder_forward_shape():
    model = EdgeCompatibilityModel(vocab_size=32, embedding_dim=8, hidden_dim=12)
    parent = torch.tensor([[2, 3, 0], [4, 0, 0]], dtype=torch.long)
    child = torch.tensor([[5, 6, 0], [7, 8, 0]], dtype=torch.long)
    logits = model(parent, child)
    assert logits.shape == (2,)


def test_encode_path_uses_unknown_token():
    vocab = {"<pad>": 0, "<unk>": 1, "app": 2}
    encoded = encode_path("app/new_module.py", vocab, width=8)
    assert encoded[0] == 2
    assert 1 in encoded
