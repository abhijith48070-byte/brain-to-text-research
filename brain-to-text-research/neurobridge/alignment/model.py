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
    """Fit ridge regression with an unregularised intercept.

    Uses the primal solve when features <= observations and the dual solve
    otherwise, avoiding a large feature-by-feature matrix for neural data.
    """
    if alpha <= 0:
        raise ValueError("alpha must be positive")
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or len(x) < 2:
        raise ValueError("x and y must be paired 2D arrays with at least two rows")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("x and y must contain only finite values")
    xm, ym = x.mean(0), y.mean(0)
    xc, yc = x - xm, y - ym
    if xc.shape[1] <= xc.shape[0]:
        w = np.linalg.solve(xc.T @ xc + alpha * np.eye(xc.shape[1]), xc.T @ yc)
    else:
        w = xc.T @ np.linalg.solve(xc @ xc.T + alpha * np.eye(xc.shape[0]), yc)
    return np.concatenate([w, (ym - xm @ w)[None, :]], axis=0)

def predict_ridge(x: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float64) @ weights[:-1] + weights[-1]


def fit_contrastive(x, y, *, validation_x=None, validation_y=None, epochs=100,
                    batch_size=32, lr=1e-3, hidden_dim=256, temperature=0.07,
                    seed=7, device="cpu", patience=15):
    """Train a projector and select its epoch using validation retrieval MRR.

    The held-out test set must not be passed here. If validation data are
    omitted, the final epoch is returned (useful for unit tests only).
    """
    if epochs < 1 or batch_size < 2 or patience < 1:
        raise ValueError("epochs, patience must be >=1 and batch_size >=2")
    if (validation_x is None) != (validation_y is None):
        raise ValueError("validation_x and validation_y must be supplied together")
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(device)
    x_t = torch.as_tensor(x, dtype=torch.float32, device=device)
    y_t = F.normalize(torch.as_tensor(y, dtype=torch.float32, device=device), dim=-1)
    if len(x_t) < 2:
        raise ValueError("at least two training pairs are required")
    model = NeuralProjector(x_t.shape[1], y_t.shape[1], hidden_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    best_state, best_score, best_epoch, stale = None, -float("inf"), epochs, 0
    vx_t = vy_t = None
    if validation_x is not None:
        if len(validation_x) < 2:
            raise ValueError("validation set needs at least two paired observations")
        vx_t = torch.as_tensor(validation_x, dtype=torch.float32, device=device)
        vy_np = np.asarray(validation_y, dtype=np.float32)
        model_selection_targets = vy_np
    model.train()
    for epoch in range(1, epochs + 1):
        order = torch.randperm(len(x_t), generator=generator).to(device)
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            if len(idx) < 2:
                continue
            opt.zero_grad(set_to_none=True)
            loss = symmetric_info_nce(model(x_t[idx]), y_t[idx], temperature)
            loss.backward()
            opt.step()
        if vx_t is not None:
            model.eval()
            with torch.no_grad():
                val_pred = model(vx_t).cpu().numpy()
            from .metrics import retrieval_metrics
            score = retrieval_metrics(val_pred, model_selection_targets)["mean_reciprocal_rank"]
            if score > best_score + 1e-12:
                best_score, best_epoch, stale = score, epoch, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
            model.train()
            if stale >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    model.selected_epoch_ = int(best_epoch)
    model.validation_mrr_ = None if best_state is None else float(best_score)
    return model
