"""Deterministic weighted sampling for LionAI's mixed training dataset.

This module deliberately has no PyTorch dependency. A future trainer can pass the
returned indices to any Dataset/DataLoader implementation.
"""
from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from typing import Any


def sample_training_indices(
    rows: Sequence[Mapping[str, Any]],
    *,
    num_samples: int | None = None,
    seed: int = 20261217,
    split: str = "train",
) -> list[int]:
    """Draw weighted row indices with replacement; training split only.

    The mixer's metadata.sampling_weight controls each row's probability.
    The default epoch length equals the number of source rows, so a 25% curated
    sampling share yields approximately 25% curated draws per epoch, while
    naturally oversampling the smaller curated set.
    """
    if split != "train":
        raise ValueError("weighted sampling is restricted to the train split")
    if not rows:
        raise ValueError("cannot sample an empty training dataset")
    if num_samples is None:
        num_samples = len(rows)
    if not isinstance(num_samples, int) or isinstance(num_samples, bool) or num_samples <= 0:
        raise ValueError("num_samples must be a positive integer")

    weights: list[float] = []
    for index, row in enumerate(rows):
        metadata = row.get("metadata")
        if not isinstance(metadata, Mapping):
            raise ValueError(f"row {index} has no metadata object")
        raw_weight = metadata.get("sampling_weight")
        if isinstance(raw_weight, bool) or not isinstance(raw_weight, (int, float)):
            raise ValueError(f"row {index} has an invalid sampling_weight")
        weight = float(raw_weight)
        if not math.isfinite(weight) or weight < 0:
            raise ValueError(f"row {index} has an invalid sampling_weight")
        weights.append(weight)

    if not any(weight > 0 for weight in weights):
        raise ValueError("at least one row must have a positive sampling_weight")

    return random.Random(seed).choices(range(len(rows)), weights=weights, k=num_samples)
