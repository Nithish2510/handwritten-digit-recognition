"""Dataset helpers for the local scikit-learn digits sample."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import load_digits

IMAGE_SIZE = 8
PIXEL_MAX = 16
FEATURE_COUNT = IMAGE_SIZE * IMAGE_SIZE


def load_digit_data() -> tuple[np.ndarray, np.ndarray]:
    """Return normalized 64-pixel feature rows and integer digit labels."""
    dataset = load_digits()
    features = dataset.data.astype(np.float32) / PIXEL_MAX
    labels = dataset.target.astype(np.int64)
    return features, labels
