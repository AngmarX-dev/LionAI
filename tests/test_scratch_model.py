import pytest

from lionai.scratch_model import ScratchConfig


def test_scratch_config_validates_dimensions():
    config = ScratchConfig(vocab_size=512, context_size=64, d_model=64, n_heads=4, n_layers=2)
    config.validate()
    assert config.to_dict()["vocab_size"] == 512


def test_scratch_config_rejects_non_divisible_heads():
    with pytest.raises(ValueError, match="divisible"):
        ScratchConfig(vocab_size=512, d_model=63, n_heads=4).validate()


def test_rope_requires_even_head_dimension():
    with pytest.raises(ValueError, match="even"):
        ScratchConfig(vocab_size=512, d_model=30, n_heads=2).validate()


def test_llama_decoder_forward_and_parameter_count():
    torch = pytest.importorskip("torch")
    from lionai.scratch_model import LionDecoder, count_parameters

    model = LionDecoder(ScratchConfig(vocab_size=128, context_size=16, d_model=32, n_heads=4, n_layers=1))
    output = model(torch.randint(0, 128, (2, 8)))
    assert tuple(output.shape) == (2, 8, 128)
    assert count_parameters(model) > 0
