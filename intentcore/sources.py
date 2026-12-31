"""Concept sources: where observations come from.

To connect a real decoder later, implement ``ConceptSource.read`` so it returns an Observation whose
probabilities are the decoder's calibrated class probabilities per slot. Nothing else in the core changes.
Only ManualSource, SimulatedDecoder and ReplaySource exist and are tested here. A live EEG source
(for example over Lab Streaming Layer) is deliberately not included until it can be tested on hardware.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Mapping, Protocol

from .errors import SourceError
from .observation import Observation, SlotObservation, observation_from_concepts
from .vocab import Vocabulary


class ConceptSource(Protocol):
    def read(self) -> Observation: ...


class ManualSource:
    """Concepts typed or chosen by a person. Trusted, one-hot."""

    def __init__(self, vocab: Vocabulary, concepts: Mapping[str, str]):
        self._obs = observation_from_concepts(vocab, concepts, "manual")

    def read(self) -> Observation:
        return self._obs


def _softmax(xs: list[float]) -> list[float]:
    m = max(xs)
    e = [math.exp(x - m) for x in xs]
    s = sum(e)
    return [v / s for v in e]


class SimulatedDecoder:
    """A synthetic decoder for testing and planning: the true value gets a logit boost of ``margin``
    over Gaussian noise, then a softmax. Larger margin means a more accurate decoder. It is a stand-in,
    not a model of real brain signals."""

    def __init__(self, vocab: Vocabulary, margin: float = 2.0, noise_std: float = 1.0, seed: int = 0):
        if noise_std <= 0:
            raise ValueError("noise_std must be positive")
        self.vocab, self.margin, self.noise_std = vocab, margin, noise_std
        self.rng = random.Random(seed)

    def slot_probs(self, slot: str, truth: str) -> dict[str, float]:
        values = self.vocab.slot(slot).values
        if truth not in values:
            raise SourceError(f"{truth!r} is not a value of slot {slot!r}")
        logits = [self.rng.gauss(0.0, self.noise_std) + (self.margin if v == truth else 0.0) for v in values]
        return dict(zip(values, _softmax(logits)))

    def observe(self, truth: Mapping[str, str]) -> Observation:
        obs = Observation({s: SlotObservation(s, self.slot_probs(s, v)) for s, v in truth.items()},
                          "simulated")
        obs.validate(self.vocab)
        return obs


class ReplaySource:
    """Replays recorded decoder output from a JSON list: [{"source": "...", "slots": {slot: {value: p}}}]."""

    def __init__(self, vocab: Vocabulary, path: str | Path):
        try:
            rows = json.loads(Path(path).read_text())
        except (OSError, ValueError) as exc:
            raise SourceError(f"cannot read replay file: {exc}") from exc
        if not isinstance(rows, list):
            raise SourceError("replay file must contain a list")
        self._items = []
        for i, row in enumerate(rows):
            try:
                obs = Observation({s: SlotObservation(s, p) for s, p in row["slots"].items()},
                                  row.get("source", "replay"))
                obs.validate(vocab)
            except Exception as exc:
                raise SourceError(f"replay item {i} is invalid: {exc}") from exc
            self._items.append(obs)
        self._i = 0

    def read(self) -> Observation:
        if self._i >= len(self._items):
            raise SourceError("replay exhausted")
        obs = self._items[self._i]
        self._i += 1
        return obs
