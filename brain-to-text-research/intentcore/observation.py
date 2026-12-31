"""What a concept source hands to the core: a probability distribution per slot."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Mapping

from .errors import ObservationError
from .vocab import Vocabulary

# Input typed or clicked by a person is trusted directly. Decoded or simulated input goes through the gate.
TRUSTED_SOURCES = frozenset({"manual", "clarification"})


@dataclass(frozen=True)
class SlotObservation:
    slot: str
    probs: Mapping[str, float]

    def __post_init__(self):
        if not self.probs:
            raise ObservationError(f"{self.slot}: no probabilities")
        total = 0.0
        for value, p in self.probs.items():
            if not isinstance(p, (int, float)) or isinstance(p, bool) or not math.isfinite(p) or p < 0:
                raise ObservationError(f"{self.slot}/{value}: invalid probability {p!r}")
            total += p
        if total <= 0 or abs(total - 1.0) > 1e-3:
            raise ObservationError(f"{self.slot}: probabilities must sum to 1 (got {total:.4f})")
        object.__setattr__(self, "probs", {v: p / total for v, p in self.probs.items()})

    def ranked(self) -> list[tuple[str, float]]:
        """Values from most to least likely; ties break alphabetically so results are deterministic."""
        return sorted(self.probs.items(), key=lambda kv: (-kv[1], kv[0]))

    def top(self) -> tuple[str, float]:
        return self.ranked()[0]


@dataclass(frozen=True)
class Observation:
    slots: Mapping[str, SlotObservation]
    source: str
    timestamp: float = field(default_factory=time.time)
    trusted_slots: frozenset = frozenset()     # slots a person typed or clicked, even if the rest was decoded

    def is_trusted(self, slot: str) -> bool:
        return self.source in TRUSTED_SOURCES or slot in self.trusted_slots

    def validate(self, vocab: Vocabulary) -> None:
        if not self.slots:
            raise ObservationError("observation has no slots")
        for name, so in self.slots.items():
            if name not in vocab.slots:
                raise ObservationError(f"unknown slot {name!r}")
            if so.slot != name:
                raise ObservationError(f"slot key {name!r} does not match {so.slot!r}")
            allowed = set(vocab.slot(name).values)
            extra = set(so.probs) - allowed
            if extra:
                raise ObservationError(f"{name}: values outside the vocabulary: {sorted(extra)}")


def one_hot(vocab: Vocabulary, slot: str, value: str) -> SlotObservation:
    if not vocab.has(slot, value):
        raise ObservationError(f"{slot}={value!r} is not in the vocabulary")
    return SlotObservation(slot, {v: float(v == value) for v in vocab.slot(slot).values})


def observation_from_concepts(vocab: Vocabulary, concepts: Mapping[str, str],
                              source: str = "manual") -> Observation:
    obs = Observation({s: one_hot(vocab, s, v) for s, v in concepts.items()}, source)
    obs.validate(vocab)
    return obs
