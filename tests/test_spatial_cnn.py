"""Unit tests for the PyTorch spatial patch CNN baseline."""

import numpy as np

from understory_flood.spatial_cnn import extract_patches, train_predict_patch_cnn


def test_extract_patches_shape():
    stack = np.zeros((4, 20, 20), dtype=np.float32)
    rows = np.array([0, 10, 19])
    cols = np.array([0, 10, 19])
    p = extract_patches(stack, rows, cols, patch_size=9)
    assert p.shape == (3, 4, 9, 9)


def test_patch_cnn_trains_and_returns_valid_probs():
    rng = np.random.default_rng(0)
    X_tr = rng.normal(size=(64, 3, 9, 9)).astype(np.float32)
    y_tr = (X_tr[:, 0, 4, 4] > 0).astype(int)
    X_te = rng.normal(size=(16, 3, 9, 9)).astype(np.float32)
    probs = train_predict_patch_cnn(X_tr, y_tr, X_te, epochs=2, batch_size=16, seed=0)
    assert probs.shape == (16,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
