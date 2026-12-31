"""Local user profile. Only the fields a task needs are ever passed on (data minimisation)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

TONES = ("polite", "formal", "casual")


@dataclass(frozen=True)
class Contact:
    name: str
    title: str = ""


@dataclass(frozen=True)
class UserProfile:
    name: str
    tone: str = "polite"
    signature: str = ""
    contacts: Mapping[str, Contact] = field(default_factory=dict)

    def __post_init__(self):
        if not self.name.strip():
            raise ValueError("profile needs a name")
        if self.tone not in TONES:
            raise ValueError(f"tone must be one of {TONES}")

    def context_for(self, task: str, concepts: Mapping[str, str]) -> dict:
        ctx = {"user_name": self.name, "tone": self.tone}
        if self.signature:
            ctx["signature"] = self.signature
        if task == "email":
            role = concepts.get("recipient", "")
            contact = self.contacts.get(role)
            ctx["recipient"] = {"role": role, **({"name": contact.name, "title": contact.title} if contact else {})}
        return ctx

    @classmethod
    def from_dict(cls, d: Mapping) -> "UserProfile":
        contacts = {r: Contact(**c) for r, c in d.get("contacts", {}).items()}
        return cls(d["name"], d.get("tone", "polite"), d.get("signature", ""), contacts)

    @classmethod
    def load(cls, path: str | Path) -> "UserProfile":
        return cls.from_dict(json.loads(Path(path).read_text()))


EXAMPLE_PROFILE = UserProfile(
    name="Alex", tone="polite",
    contacts={"boss": Contact("Ms. Rao", "Manager"), "professor": Contact("Professor Iyer")},
)
