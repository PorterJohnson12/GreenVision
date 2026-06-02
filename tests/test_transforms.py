"""Tests for the transform pipelines, especially val_tf determinism (the
inference-parity contract) and output shape."""

import numpy as np
import torch
from PIL import Image

from greenvision import constants as c
from greenvision.transforms import train_tf, val_tf


def _dummy_image() -> Image.Image:
    """A deterministic, non-uniform RGB image."""
    arr = (np.arange(256 * 256 * 3) % 256).astype("uint8").reshape(256, 256, 3)
    return Image.fromarray(arr, mode="RGB")


def test_val_tf_output_shape():
    out = val_tf(_dummy_image())
    assert out.shape == (3, c.IMAGE_SIZE, c.IMAGE_SIZE)


def test_val_tf_is_deterministic():
    img = _dummy_image()
    assert torch.allclose(val_tf(img), val_tf(img))


def test_val_tf_normalizes():
    # With ImageNet normalization the tensor should have negative values, not [0,1].
    out = val_tf(_dummy_image())
    assert out.min() < 0.0


def test_train_tf_output_shape():
    out = train_tf(_dummy_image())
    assert out.shape == (3, c.IMAGE_SIZE, c.IMAGE_SIZE)
