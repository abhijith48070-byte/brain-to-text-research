from __future__ import annotations

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


class NeuralProjector(nn.Module):
    """Maps a neural embedding into a fixed semantic embedding space."""
    def __init__(self, neural_dim: int, semantic_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(neural_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, semantic_dim),
        )

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


def symmetric_info_nce(neural_projected, semantic, temperature: float = 0.07):
    """Symmetric paired contrastive loss. Each row is the positive pair for the same row."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    a = F.normalize(neural_projected, dim=-1)
    b = F.normalize(semantic, dim=-1)
    logits = (a @ b.T) / temperature
    targets = torch.arange(logits.shape[0], device=logits.device)
    return (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets)) / 2


def fit_ridge(x: np.ndarray, y: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """Closed-form ridge baseline with an unregularised intercept."""
    if alpha < 0:
        raise ValueError("alpha must be non-negative")
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    xm, ym = x.mean(0), y.mean(0)
    xc, yc = x - xm, y - ym
    w = np.linalg.solve(xc.T @ xc + alpha * np.eye(x.shape[1]), xc.T @ yc)
    return np.concatenate([w, (ym - xm @ w)[None, :]], axis=0)


def predict_ridge(x: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float64) @ weights[:-1] + weights[-1]


def fit_contrastive(x, y, *, epochs=100, batch_size=32, lr=1e-3, hidden_dim=256,
                    temperature=0.07, seed=7, device="cpu"):
    if epochs < 1 or batch_size < 2:
        raise ValueError("epochs must be >=1 and batch_size >=2")
    torch.manual_seed(seed)
    device = torch.device(device)
    x_t = torch.as_tensor(x, dtype=torch.float32, device=device)
    y_t = F.normalize(torch.as_tensor(y, dtype=torch.float32, device=device), dim=-1)
    model = NeuralProjector(x_t.shape[1], y_t.shape[1], hidden_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    model.train()
    for _ in range(epochs):
        order = torch.randperm(len(x_t), generator=generator).to(device)
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            if len(idx) < 2:
                continue
            opt.zero_grad(set_to_none=True)
            loss = symmetric_info_nce(model(x_t[idx]), y_t[idx], temperature)
            loss.backward()
            opt.step()
    model.eval()
    return model
