"""What is allowed to happen, and with what evidence. Default deny.

A decoded signal alone never authorises spending or irreversible actions. Version 0 ships only draft-level tools,
so higher tiers exist to document the rule and are blocked because no executor is registered for them.
"""
from __future__ import annotations

import enum
from dataclasses import dataclass


class Risk(enum.IntEnum):
    DRAFT = 1          # produces text or a spec for the user to review; nothing leaves the machine
    SEND = 2           # sends a message to another person
    SPEND = 3          # spends money or books something
    IRREVERSIBLE = 4   # cannot be undone


@dataclass(frozen=True)
class Evidence:
    slots_confident: bool       # every required slot passed the gate
    trusted_input: bool         # the user typed or clicked it, as opposed to a decoded signal
    explicit_confirm: bool = False


@dataclass(frozen=True)
class Verdict:
    allowed: bool
    reason: str


class Policy:
    def authorize(self, risk: Risk, ev: Evidence) -> Verdict:
        if not (ev.slots_confident or ev.trusted_input):
            return Verdict(False, "required concepts are not confident enough")
        if risk == Risk.DRAFT:
            return Verdict(True, "draft only")
        if not ev.explicit_confirm:
            return Verdict(False, f"{risk.name.lower()} actions need explicit confirmation")
        if risk >= Risk.SPEND and not ev.trusted_input:
            return Verdict(False, "a decoded signal alone cannot authorise spending or irreversible actions")
        return Verdict(True, "confirmed")
