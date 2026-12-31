"""The closed concept vocabulary: slots, their allowed values, and what each task needs.

The decoder only ever outputs values from this vocabulary, which keeps the language model's
input small, typed and free of arbitrary text.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from .errors import IntentCoreError


@dataclass(frozen=True)
class Slot:
    name: str
    values: tuple[str, ...]

    def __post_init__(self):
        if not self.values or len(set(self.values)) != len(self.values):
            raise ValueError(f"slot {self.name!r} needs unique, non-empty values")


@dataclass(frozen=True)
class TaskSpec:
    required: tuple[str, ...]
    optional: tuple[str, ...] = ()


class Vocabulary:
    def __init__(self, slots: Mapping[str, Slot], tasks: Mapping[str, TaskSpec]):
        self.slots = dict(slots)
        self.tasks = dict(tasks)
        if "task" not in self.slots:
            raise IntentCoreError("vocabulary needs a 'task' slot")
        if set(self.slots["task"].values) != set(self.tasks):
            raise IntentCoreError("values of the 'task' slot must match the task specifications")
        for name, spec in self.tasks.items():
            for slot in spec.required + spec.optional:
                if slot not in self.slots or slot == "task":
                    raise IntentCoreError(f"task {name!r} refers to unknown slot {slot!r}")

    def slot(self, name: str) -> Slot:
        try:
            return self.slots[name]
        except KeyError:
            raise IntentCoreError(f"unknown slot {name!r}") from None

    def has(self, slot: str, value: str) -> bool:
        return slot in self.slots and value in self.slots[slot].values


def default_vocabulary() -> Vocabulary:
    slots = {s.name: s for s in [
        Slot("task", ("email", "game", "reservation")),
        Slot("state", ("sick", "bored", "tired", "stressed")),
        Slot("recipient", ("boss", "professor", "friend", "family")),
        Slot("purpose", ("leave", "extension", "meeting", "thanks", "apology")),
        Slot("players", ("one", "two", "group")),
        Slot("theme", ("fighting", "adventure", "mystery", "comedy")),
        Slot("mode", ("scripted", "improvise")),
        Slot("venue", ("restaurant", "cafe", "cinema")),
        Slot("when", ("today", "tomorrow", "weekend")),
    ]}
    tasks = {
        "email": TaskSpec(required=("recipient", "purpose"), optional=("state",)),
        "game": TaskSpec(required=("players", "theme"), optional=("state", "mode")),
        "reservation": TaskSpec(required=("venue", "when")),
    }
    return Vocabulary(slots, tasks)
