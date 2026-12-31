"""Synthetic EEG-like data for testing the pipeline without downloads. Not brain data: never report these numbers.

Each class raises the variance of a different latent source (like event-related desynchronisation). The second
session uses a perturbed spatial mixing and a weaker effect, which imitates the drift seen between recording days.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_synthetic(n_classes: int = 2, strength: float = 2.0, drift: float = 0.5, seed: int = 0,
                   n_channels: int = 8, n_times: int = 250, per_class_per_run: int = 12, n_runs: int = 6):
    rng = np.random.default_rng(seed)
    names = ["left_hand", "right_hand", "feet", "tongue"][:n_classes]
    mixing = rng.normal(size=(n_channels, n_channels))
    mixing_drifted = mixing + drift * rng.normal(size=mixing.shape)
    Xs, ys, rows = [], [], []
    for session, (mix, gain) in zip(["0train", "1test"], [(mixing, strength), (mixing_drifted, 1 + (strength - 1) * (1 - drift))]):
        for run in range(n_runs):
            labels = np.repeat(np.arange(n_classes), per_class_per_run)
            rng.shuffle(labels)
            for c in labels:
                scale = np.ones(n_channels)
                scale[[2 * c, 2 * c + 1]] = gain
                sources = rng.normal(size=(n_channels, n_times)) * scale[:, None]
                Xs.append(mix @ sources + 0.5 * rng.normal(size=(n_channels, n_times)))
                ys.append(names[c])
                rows.append((session, str(run)))
    return np.stack(Xs), np.asarray(ys), pd.DataFrame(rows, columns=["session", "run"])
