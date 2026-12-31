"""Does the certified-risk gate keep its promise when the decoder is used on a different recording day?

For each person: train on day 1, calibrate the gate, then deploy on day 2 and count how often the gate acts and
how often those actions are wrong. Three questions are answered with the same numbers:
  1. calibrated on day 1, deployed on day 2 (what happens if you never recalibrate);
  2. calibrated on the first runs of day 2, deployed on the rest (what happens if you recalibrate each session);
  3. what multi-concept actions (several trials chained) would cost.
"""
from __future__ import annotations

import numpy as np

from intentcore.errors import GateError
from intentcore.gate import RiskControlledGate, clopper_pearson_upper

from .decoder import fit_predict_proba, out_of_fold_proba


def confidence_and_correct(proba, classes, y):
    pred = classes[proba.argmax(axis=1)]
    return proba.max(axis=1), pred == np.asarray(y)


def calibrate(conf, correct, target_risk, delta):
    """Return a threshold (infinity means never act) using the intentcore risk-controlled gate."""
    gate = RiskControlledGate(target_risk, delta, min_trials=min(100, max(20, len(conf))))
    try:
        gate.fit(list(conf), list(correct))
    except GateError:
        return float("inf")
    return gate.tau


def deploy(conf, correct, tau, target_risk, delta):
    accepted = conf >= tau
    n_acc = int(accepted.sum())
    wrong = int((~correct[accepted]).sum())
    return {"threshold": None if np.isinf(tau) else float(tau), "trials": int(len(conf)), "acted": n_acc,
            "coverage": n_acc / len(conf) if len(conf) else 0.0,
            "observed_risk": wrong / n_acc if n_acc else None,
            "risk_upper_bound_95": clopper_pearson_upper(wrong, n_acc, 0.05) if n_acc else None,
            "promise_kept": (wrong / n_acc <= target_risk) if n_acc else None}


def chain_actions(conf, correct, tau_trial, k, rng):
    """Group held-out trials into disjoint chains of k (an action needs k concepts). Returns acted and wrong counts."""
    idx = rng.permutation(len(conf))
    n_chains = len(idx) // k
    if n_chains == 0:
        return {"chains": 0, "acted": 0, "wrong": 0, "naive_wrong_rate": None, "observed_risk": None}
    groups = idx[: n_chains * k].reshape(n_chains, k)
    chain_ok = correct[groups].all(axis=1)
    chain_accept = (conf[groups] >= tau_trial).all(axis=1)
    acted = int(chain_accept.sum())
    wrong = int((~chain_ok[chain_accept]).sum())
    return {"chains": int(n_chains), "acted": acted, "wrong": wrong,
            "naive_wrong_rate": float((~chain_ok).mean()), "observed_risk": wrong / acted if acted else None}


def subject_report(X, y, meta, target_risk=0.1, delta=0.1, k=3, recal_runs=2, seed=0):
    sessions = sorted(meta["session"].unique())
    if len(sessions) < 2:
        raise ValueError("need two recording sessions")
    s1, s2 = sessions[0], sessions[1]
    m1, m2 = (meta["session"] == s1).to_numpy(), (meta["session"] == s2).to_numpy()
    runs2 = sorted(meta.loc[m2, "run"].unique())
    rng = np.random.default_rng(seed)

    proba_oof, classes = out_of_fold_proba(X[m1], y[m1], meta.loc[m1, "run"].to_numpy())
    conf_oof, ok_oof = confidence_and_correct(proba_oof, classes, y[m1])
    proba2, classes2 = fit_predict_proba(X[m1], y[m1], X[m2])
    conf2, ok2 = confidence_and_correct(proba2, classes2, y[m2])

    report = {"classes": len(classes), "accuracy_day1_cross_validated": float(ok_oof.mean()),
              "accuracy_day2": float(ok2.mean()), "chance": 1 / len(classes)}

    tau = calibrate(conf_oof, ok_oof, target_risk, delta)
    report["no_recalibration"] = deploy(conf2, ok2, tau, target_risk, delta)

    cal_mask = meta.loc[m2, "run"].isin(runs2[:recal_runs]).to_numpy()
    tau_r = calibrate(conf2[cal_mask], ok2[cal_mask], target_risk, delta)
    report["with_recalibration"] = deploy(conf2[~cal_mask], ok2[~cal_mask], tau_r, target_risk, delta)

    tau_k = calibrate(conf_oof, ok_oof, target_risk / k, delta)       # per-concept risk shared across k concepts
    report["chained_actions"] = {"concepts_per_action": k, **chain_actions(conf2, ok2, tau_k, k, rng)}
    return report


def summarise(reports: dict, target_risk: float) -> str:
    def row(name, r):
        a, b, c = r["no_recalibration"], r["with_recalibration"], r["chained_actions"]
        def fmt(x):
            return "-" if x is None else f"{x:.0%}"
        return (f"{name:>9} {r['accuracy_day1_cross_validated']:6.0%} {r['accuracy_day2']:6.0%} "
                f"{a['coverage']:7.0%} {fmt(a['observed_risk']):>6} "
                f"{b['coverage']:7.0%} {fmt(b['observed_risk']):>6} "
                f"{c['acted']:>3}/{c['chains']:<3} {fmt(c['observed_risk']):>6}")
    head = (f"{'person':>9} {'acc d1':>6} {'acc d2':>6} {'act d2':>7} {'wrong':>6} {'act rec':>7} {'wrong':>6} "
            f"{'chain':>7} {'wrong':>6}")
    lines = [f"target error among taken actions: {target_risk:.0%}   (acc = accuracy, act = share of trials the gate acts on)", head]
    lines += [row(str(s), r) for s, r in reports.items()]
    kept = [r["no_recalibration"]["promise_kept"] for r in reports.values() if r["no_recalibration"]["acted"]]
    kept_r = [r["with_recalibration"]["promise_kept"] for r in reports.values() if r["with_recalibration"]["acted"]]
    lines.append(f"\npeople the gate acts for, no recalibration: {len(kept)}/{len(reports)}; promise kept for {sum(kept)}")
    lines.append(f"people the gate acts for, with recalibration: {len(kept_r)}/{len(reports)}; promise kept for {sum(kept_r)}")
    return "\n".join(lines)
