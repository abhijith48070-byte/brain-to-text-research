from __future__ import annotations
import numpy as np


def retrieval_metrics(predicted, targets):
    """Paired retrieval metrics; row i must retrieve target row i from the candidate set."""
    p = np.array(predicted, dtype=np.float64, copy=True)
    t = np.array(targets, dtype=np.float64, copy=True)
    if p.ndim != 2 or t.ndim != 2 or len(p) != len(t) or len(p) < 2:
        raise ValueError("predicted and targets must be paired 2D arrays with at least two rows")
    p /= np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-12)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    sim = p @ t.T
    order = np.argsort(-sim, axis=1)
    ranks = np.empty(len(p), dtype=np.int64)
    for i in range(len(p)):
        ranks[i] = int(np.flatnonzero(order[i] == i)[0]) + 1
    return {
        "n_queries": int(len(p)),
        "recall_at_1": float(np.mean(ranks <= 1)),
        "recall_at_5": float(np.mean(ranks <= min(5, len(p)))),
        "median_rank": float(np.median(ranks)),
        "mean_reciprocal_rank": float(np.mean(1.0 / ranks)),
    }
