"""Compact PyTorch spatial patch CNN baseline for multi-sensor flood mapping.

Uses neighborhood context (e.g. 9x9 patches at 30 m = 270x270 m window) so the
model sees local topographic drainage gradients and SAR double-bounce texture
around each target pixel, complementing pixel-wise tabular GBDT baselines.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class FloodPatchCNN(nn.Module):
    """Lightweight residual-style 2D CNN mapping (C, P, P) patch -> flood logit."""

    def __init__(self, in_channels: int, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(hidden, hidden * 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden * 2),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(hidden * 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def extract_patches(
    stack: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    patch_size: int = 9,
) -> np.ndarray:
    """Extract zero-padded (N, C, P, P) patches centered on (rows, cols)."""
    pad = patch_size // 2
    padded = np.pad(stack, ((0, 0), (pad, pad), (pad, pad)), mode="edge")
    n = len(rows)
    c = stack.shape[0]
    out = np.empty((n, c, patch_size, patch_size), dtype=np.float32)
    for i in range(n):
        r, col = int(rows[i]), int(cols[i])
        out[i] = padded[:, r : r + patch_size, col : col + patch_size]
    return out


def train_predict_patch_cnn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    epochs: int = 12,
    batch_size: int = 128,
    lr: float = 1e-3,
    seed: int = 42,
) -> np.ndarray:
    """Standardize per-channel, train FloodPatchCNN on CPU/CUDA, return test probs."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Fit channel mean/std on training patches only (zero leakage!)
    mean = np.nanmean(X_train, axis=(0, 2, 3), keepdims=True)
    std = np.nanstd(X_train, axis=(0, 2, 3), keepdims=True) + 1e-6
    mean = np.nan_to_num(mean, nan=0.0)
    std = np.where(np.isfinite(std) & (std > 1e-6), std, 1.0)

    X_tr = np.nan_to_num((X_train - mean) / std, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    X_te = np.nan_to_num((X_test - mean) / std, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    pos_rate = float(np.mean(y_train))
    pos_weight = torch.tensor([(1.0 - pos_rate) / max(pos_rate, 1e-4)], device=device, dtype=torch.float32)

    ds_tr = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_train.astype(np.float32)))
    loader = DataLoader(ds_tr, batch_size=batch_size, shuffle=True)

    model = FloodPatchCNN(in_channels=X_tr.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    model.train()
    for _ in range(epochs):
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = loss_fn(model(bx), by)
            loss.backward()
            opt.step()

    model.eval()
    probs = []
    with torch.no_grad():
        for start in range(0, len(X_te), 256):
            bx = torch.from_numpy(X_te[start : start + 256]).to(device)
            probs.append(torch.sigmoid(model(bx)).cpu().numpy())
    return np.concatenate(probs)
