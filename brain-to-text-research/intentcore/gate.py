"""Confidence gates: decide whether to act, ask, or abstain.

RiskControlledGate is the one that governs acting. It works on the whole action (every concept the action needs):
from calibration trials it picks the lowest confidence threshold at which the error rate among accepted actions is
certified (Clopper-Pearson upper bound, fixed-sequence testing) to be at most ``target_risk`` with confidence
``1 - delta``. This holds if calibration and live data are exchangeable, which EEG sessions may violate, so
recalibrate every session and monitor the live error rate.

ConformalGate gives per-slot prediction sets. Coverage of each set does not bound the error of an action that
combines several slots, so it is used to offer plausible options when asking a question, not to authorise acting.
It uses split conformal prediction. From calibration data it finds a threshold so that the
prediction set contains the true value with probability at least 1 - alpha, if calibration and test data
are exchangeable. A slot is CONFIDENT only when the set holds exactly one value. EEG drifts across sessions,
so exchangeability can fail. Recalibrate every session, and consider the adaptive update (``adaptive_gamma``),
which tracks coverage online from confirmed outcomes. The gate fails closed: an uncalibrated slot raises.
"""
from __future__ import annotations

import enum
import math
from dataclasses import dataclass
from typing import Mapping, Sequence

from .errors import GateError
from .observation import SlotObservation


class Status(enum.Enum):
    CONFIDENT = "confident"
    AMBIGUOUS = "ambiguous"
    EMPTY = "empty"


@dataclass(frozen=True)
class SlotDecision:
    slot: str
    status: Status
    value: str | None          # set only when CONFIDENT
    candidates: tuple[str, ...]
    top_prob: float


def conformal_threshold(scores: Sequence[float], alpha: float) -> float:
    """Finite-sample corrected quantile: the ceil((n+1)(1-alpha))-th smallest score, or inf if n is too small."""
    n = len(scores)
    if n == 0:
        return math.inf
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n:
        return math.inf
    return sorted(scores)[k - 1]


class ConformalGate:
    def __init__(self, alpha: float = 0.1, min_calibration: int = 20, adaptive_gamma: float = 0.0):
        if not 0 < alpha < 1:
            raise ValueError("alpha must be between 0 and 1")
        self.alpha, self.min_calibration, self.gamma = alpha, min_calibration, adaptive_gamma
        self._scores: dict[str, list[float]] = {}
        self._alpha_t: dict[str, float] = {}

    def fit(self, slot: str, probs: Sequence[Mapping[str, float]], labels: Sequence[str]) -> None:
        if len(probs) != len(labels):
            raise GateError("probs and labels differ in length")
        if len(probs) < self.min_calibration:
            raise GateError(f"{slot}: need at least {self.min_calibration} calibration examples, got {len(probs)}")
        scores = []
        for p, label in zip(probs, labels):
            if label not in p:
                raise GateError(f"{slot}: label {label!r} missing from probabilities")
            scores.append(1.0 - p[label])
        self._scores[slot] = scores
        self._alpha_t[slot] = self.alpha

    def _qhat(self, slot: str) -> float:
        if slot not in self._scores:
            raise GateError(f"slot {slot!r} is not calibrated")
        return conformal_threshold(self._scores[slot], self._alpha_t[slot])

    def prediction_set(self, so: SlotObservation) -> tuple[str, ...]:
        qhat = self._qhat(so.slot)
        return tuple(v for v, p in so.ranked() if 1.0 - p <= qhat)

    def decide(self, so: SlotObservation) -> SlotDecision:
        members = self.prediction_set(so)
        top_prob = so.top()[1]
        if len(members) == 1:
            return SlotDecision(so.slot, Status.CONFIDENT, members[0], members, top_prob)
        status = Status.AMBIGUOUS if members else Status.EMPTY
        return SlotDecision(so.slot, status, None, members, top_prob)

    def feedback(self, so: SlotObservation, truth: str) -> None:
        """Adaptive conformal update from a confirmed outcome (Gibbs and Candes). No-op unless adaptive_gamma > 0."""
        if self.gamma <= 0:
            return
        covered = truth in self.prediction_set(so)
        a = self._alpha_t[so.slot] + self.gamma * (self.alpha - (0.0 if covered else 1.0))
        self._alpha_t[so.slot] = min(0.5, max(0.001, a))


class ThresholdGate:
    """A simpler, uncalibrated alternative: confident when the top probability is high enough."""

    def __init__(self, min_confidence: float = 0.8, coverage: float = 0.9):
        self.min_confidence, self.coverage = min_confidence, coverage

    def decide(self, so: SlotObservation) -> SlotDecision:
        ranked = so.ranked()
        top_value, top_p = ranked[0]
        if top_p >= self.min_confidence:
            return SlotDecision(so.slot, Status.CONFIDENT, top_value, (top_value,), top_p)
        members, total = [], 0.0
        for v, p in ranked:
            members.append(v)
            total += p
            if total >= self.coverage:
                break
        return SlotDecision(so.slot, Status.AMBIGUOUS, None, tuple(members), top_p)


# ---- action-level risk control -------------------------------------------------------------------

def _log_binom_cdf(k: int, n: int, p: float) -> float:
    if p <= 0:
        return 0.0
    if p >= 1:
        return 0.0 if k >= n else -math.inf
    lp, lq = math.log(p), math.log1p(-p)
    terms = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq
             for i in range(k + 1)]
    m = max(terms)
    return m + math.log(sum(math.exp(t - m) for t in terms))


def clopper_pearson_upper(k: int, n: int, delta: float) -> float:
    """One-sided (1 - delta) upper confidence bound on a binomial error rate after k errors in n trials."""
    if n <= 0 or k >= n:
        return 1.0
    lo, hi, target = k / n, 1.0, math.log(delta)
    for _ in range(60):
        mid = (lo + hi) / 2
        if _log_binom_cdf(k, n, mid) > target:
            lo = mid
        else:
            hi = mid
    return hi


def action_confidence(top_probs: Sequence[float]) -> float:
    """Confidence of an action is the weakest concept it relies on. Typed concepts count as 1.0."""
    return min(top_probs) if top_probs else 1.0


class RiskControlledGate:
    def __init__(self, target_risk: float = 0.05, delta: float = 0.1, min_trials: int = 100):
        if not (0 < target_risk < 1 and 0 < delta < 1):
            raise ValueError("target_risk and delta must be between 0 and 1")
        self.target_risk, self.delta, self.min_trials = target_risk, delta, min_trials
        self.tau: float | None = None
        self.calibration_coverage = 0.0

    def fit(self, confidences: Sequence[float], correct: Sequence[bool]) -> None:
        if len(confidences) != len(correct):
            raise GateError("confidences and outcomes differ in length")
        if len(confidences) < self.min_trials:
            raise GateError(f"need at least {self.min_trials} calibration trials, got {len(confidences)}")
        pairs = sorted(zip(confidences, correct), key=lambda t: -t[0])
        n_total = len(pairs)
        stride = max(1, n_total // 200)
        # Thresholds with too few accepted actions cannot be certified even with zero errors, so the fixed
        # test sequence starts at the smallest accepted count that could pass. It depends only on the targets,
        # never on the outcomes, which keeps the fixed-sequence guarantee valid.
        start = math.ceil(math.log(self.delta) / math.log(1 - self.target_risk))
        tau, accepted, n_acc, k_wrong, next_check, i = math.inf, 0, 0, 0, start, 0
        while i < n_total:
            c = pairs[i][0]
            while i < n_total and pairs[i][0] == c:
                n_acc += 1
                k_wrong += 0 if pairs[i][1] else 1
                i += 1
            if n_acc >= next_check or i == n_total:
                if clopper_pearson_upper(k_wrong, n_acc, self.delta) <= self.target_risk:
                    tau, accepted = c, n_acc
                else:
                    break
                next_check = n_acc + stride
        self.tau = tau
        self.calibration_coverage = (accepted / n_total) if tau != math.inf else 0.0

    def accept(self, confidence: float) -> bool:
        if self.tau is None:
            raise GateError("action gate is not calibrated")
        return confidence >= self.tau
