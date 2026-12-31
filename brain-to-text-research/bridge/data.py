"""Load the public BCI Competition IV 2a motor-imagery dataset (9 people, 2 recording days each) through MOABB."""
from __future__ import annotations

import numpy as np


def load_subject(subject: int, n_classes: int):
    """Return (X in microvolts, y as class names, meta with 'session' and 'run'). Downloads on first use."""
    from moabb.datasets import BNCI2014_001
    from moabb.paradigms import LeftRightImagery, MotorImagery

    paradigm = LeftRightImagery(fmin=8, fmax=32) if n_classes == 2 else MotorImagery(n_classes=4, fmin=8, fmax=32)
    X, y, meta = paradigm.get_data(dataset=BNCI2014_001(), subjects=[subject])
    return np.asarray(X) * 1e6, np.asarray(y), meta.reset_index(drop=True)
