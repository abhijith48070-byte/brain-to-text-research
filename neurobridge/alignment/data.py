from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np


@dataclass(frozen=True)
class PairedEmbeddings:
    neural: np.ndarray
    semantic: np.ndarray
    groups: np.ndarray
    pair_ids: np.ndarray

    def __post_init__(self):
        n = self.neural.shape[0]
        if self.neural.ndim != 2 or self.semantic.ndim != 2:
            raise ValueError("neural and semantic embeddings must be 2D arrays")
        if self.semantic.shape[0] != n or len(self.groups) != n or len(self.pair_ids) != n:
            raise ValueError("neural, semantic, groups and pair_ids must have the same row count")
        if n < 4:
            raise ValueError("at least four paired observations are required")
        if not np.isfinite(self.neural).all() or not np.isfinite(self.semantic).all():
            raise ValueError("embeddings contain NaN or infinite values")
        if len(set(map(str, self.groups.tolist()))) < 2:
            raise ValueError("at least two distinct groups are required for held-out evaluation")


def load_pairs(path: str | Path) -> PairedEmbeddings:
    """Load a prepared NPZ. Required keys: neural, semantic, groups, pair_ids."""
    with np.load(Path(path), allow_pickle=False) as z:
        required = {"neural", "semantic", "groups", "pair_ids"}
        missing = required - set(z.files)
        if missing:
            raise ValueError(f"dataset missing keys: {sorted(missing)}")
        return PairedEmbeddings(
            np.asarray(z["neural"], dtype=np.float32),
            np.asarray(z["semantic"], dtype=np.float32),
            np.asarray(z["groups"]).astype(str),
            np.asarray(z["pair_ids"]).astype(str),
        )


def group_split(data: PairedEmbeddings, validation_group: str, test_group: str):
    """Strict group holdout: validation and test groups never enter training."""
    if validation_group == test_group:
        raise ValueError("validation_group and test_group must differ")
    unique = set(data.groups.tolist())
    if validation_group not in unique or test_group not in unique:
        raise ValueError(f"requested groups must exist; available groups: {sorted(unique)}")
    if len(unique - {validation_group, test_group}) == 0:
        raise ValueError("at least one separate training group is required")
    train = np.flatnonzero((data.groups != validation_group) & (data.groups != test_group))
    val = np.flatnonzero(data.groups == validation_group)
    test = np.flatnonzero(data.groups == test_group)
    return train, val, test
