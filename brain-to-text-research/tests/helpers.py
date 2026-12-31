from pathlib import Path

from intentcore import (IntentCore, Policy, RiskControlledGate, TemplatePlanner, default_vocabulary)
from intentcore.audit import AuditLog
from intentcore.profile import EXAMPLE_PROFILE
from intentcore.tools import default_tools


def make_core(tmp: Path, tau: float | None = 0.9, planner=None, tools=None, profile=EXAMPLE_PROFILE, audit=True):
    vocab = default_vocabulary()
    gate = None
    if tau is not None:
        gate = RiskControlledGate()
        gate.tau = tau
    log = AuditLog(tmp / "audit.jsonl") if audit else None
    core = IntentCore(vocab, gate, planner or TemplatePlanner(), Policy(),
                      tools if tools is not None else default_tools(tmp / "out"),
                      profile, log)
    return core, vocab, log


def peaked(vocab, slot, value, p):
    """A slot distribution with probability p on value and the rest spread evenly."""
    from intentcore.observation import SlotObservation
    values = vocab.slot(slot).values
    rest = (1 - p) / (len(values) - 1)
    return SlotObservation(slot, {v: (p if v == value else rest) for v in values})
