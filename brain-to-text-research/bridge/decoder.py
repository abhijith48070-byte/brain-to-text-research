"""A standard motor-imagery decoder that outputs class probabilities.

CSP finds spatial filters whose band power best separates the classes; the log band powers go to a multinomial
logistic regression. This is a deliberately plain baseline. The safety gate only uses the ranking of confidences,
so it does not depend on the probabilities being perfectly calibrated.
"""
from __future__ import annotations

import mne
import numpy as np
from mne.decoding import CSP
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

mne.set_log_level("ERROR")      # CSP prints a line per class otherwise


def build_decoder(n_classes: int):
    return make_pipeline(CSP(n_components=8 if n_classes > 2 else 6, reg="ledoit_wolf", log=True),
                         StandardScaler(), LogisticRegression(max_iter=2000))


def out_of_fold_proba(X, y, runs):
    """Probabilities for every trial from a model that never saw that trial's run (leave-one-run-out)."""
    groups = np.asarray(runs)
    n_splits = min(len(set(groups)), 6)
    model = build_decoder(len(set(y)))
    proba = cross_val_predict(model, X, y, groups=groups, cv=GroupKFold(n_splits=n_splits), method="predict_proba")
    return proba, np.array(sorted(set(y)))


def fit_predict_proba(X_train, y_train, X_test):
    model = build_decoder(len(set(y_train))).fit(X_train, y_train)
    return model.predict_proba(X_test), model.classes_
