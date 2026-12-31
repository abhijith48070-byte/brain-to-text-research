"""Monte Carlo estimate of end-to-end behaviour for a decoder of a given quality.

Compares always acting on the top guess against the risk-controlled gate, using a SimulatedDecoder. It shows the
trade-off between wrong actions and questions asked. It is a planning tool, not evidence about real brain signals.
"""
from __future__ import annotations

import random

from .gate import RiskControlledGate, action_confidence
from .sources import SimulatedDecoder
from .vocab import Vocabulary, default_vocabulary


def _trial(vocab: Vocabulary, decoder: SimulatedDecoder, rng: random.Random):
    task = rng.choice(list(vocab.tasks))
    truth = {"task": task, **{s: rng.choice(vocab.slot(s).values) for s in vocab.tasks[task].required}}
    obs = decoder.observe(truth)
    top = {s: obs.slots[s].top() for s in truth}
    conf = action_confidence([p for _, p in top.values()])
    return conf, all(top[s][0] == truth[s] for s in truth), [top[s][0] == truth[s] for s in truth]


def calibrate_action_gate(vocab: Vocabulary, decoder: SimulatedDecoder, rng: random.Random, n: int = 2000,
                          target_risk: float = 0.05, delta: float = 0.1) -> RiskControlledGate:
    trials = [_trial(vocab, decoder, rng) for _ in range(n)]
    gate = RiskControlledGate(target_risk, delta)
    gate.fit([t[0] for t in trials], [t[1] for t in trials])
    return gate


def run_simulation(vocab: Vocabulary | None = None, margin: float = 2.0, target_risk: float = 0.05,
                   delta: float = 0.1, n_calibration: int = 2000, n_trials: int = 5000, seed: int = 0,
                   noise_std: float = 1.0) -> dict:
    vocab = vocab or default_vocabulary()
    decoder = SimulatedDecoder(vocab, margin, noise_std, seed)
    rng = random.Random(seed + 1)
    gate = calibrate_action_gate(vocab, decoder, rng, n_calibration, target_risk, delta)
    acted = acted_wrong = naive_wrong = slots = slots_ok = 0
    for _ in range(n_trials):
        conf, correct, per_slot = _trial(vocab, decoder, rng)
        slots += len(per_slot)
        slots_ok += sum(per_slot)
        naive_wrong += not correct
        if gate.accept(conf):
            acted += 1
            acted_wrong += not correct
    return {
        "margin": margin, "target_risk": target_risk, "delta": delta, "trials": n_trials, "tau": gate.tau,
        "slot_top1_accuracy": slots_ok / slots,
        "naive_wrong_action_rate": naive_wrong / n_trials,
        "gate_act_rate": acted / n_trials,
        "gate_ask_rate": 1 - acted / n_trials,
        "wrong_given_acted": (acted_wrong / acted) if acted else 0.0,
    }


def format_report(rows: list[dict]) -> str:
    head = f"{'margin':>6} {'slot acc':>9} {'naive wrong':>12} {'gate acts':>10} {'gate asks':>10} {'wrong|acted':>12}"
    lines = [head, "-" * len(head)]
    for r in rows:
        lines.append(f"{r['margin']:6.1f} {r['slot_top1_accuracy']:9.1%} {r['naive_wrong_action_rate']:12.1%} "
                     f"{r['gate_act_rate']:10.1%} {r['gate_ask_rate']:10.1%} {r['wrong_given_acted']:12.1%}")
    return "\n".join(lines)
