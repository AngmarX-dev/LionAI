import pytest

from lionai.data.weighted_sampler import sample_training_indices


def _rows(curated=4, weak=20, weak_weight=0.6):
    return [
        {"metadata": {"dataset_source": "curated", "sampling_weight": 1.0}}
        for _ in range(curated)
    ] + [
        {"metadata": {"dataset_source": "weak", "sampling_weight": weak_weight}}
        for _ in range(weak)
    ]


def test_sampler_is_deterministic_and_uses_weighted_mix():
    rows = _rows()
    first = sample_training_indices(rows, num_samples=20000, seed=42)
    second = sample_training_indices(rows, num_samples=20000, seed=42)
    assert first == second
    curated_draws = sum(index < 4 for index in first)
    share = curated_draws / len(first)
    assert 0.23 <= share <= 0.27


def test_sampler_defaults_to_source_dataset_size():
    rows = _rows(curated=2, weak=8)
    assert len(sample_training_indices(rows, seed=7)) == len(rows)


def test_sampler_rejects_non_training_splits():
    with pytest.raises(ValueError, match="train split"):
        sample_training_indices(_rows(), split="validation")
    with pytest.raises(ValueError, match="train split"):
        sample_training_indices(_rows(), split="holdout")


@pytest.mark.parametrize("weight", [-1, float("nan"), float("inf"), True, "1"])
def test_sampler_rejects_invalid_weights(weight):
    rows = [{"metadata": {"sampling_weight": weight}}]
    with pytest.raises(ValueError, match="sampling_weight"):
        sample_training_indices(rows)


def test_sampler_rejects_all_zero_weights_and_empty_input():
    with pytest.raises(ValueError, match="positive"):
        sample_training_indices([{"metadata": {"sampling_weight": 0.0}}])
    with pytest.raises(ValueError, match="empty"):
        sample_training_indices([])


def test_sampler_rejects_bad_sample_count():
    rows = _rows()
    for count in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="num_samples"):
            sample_training_indices(rows, num_samples=count)
