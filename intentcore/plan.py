"""Strict validation of plan outputs. Anything a model returns is untrusted data until it passes here."""
from __future__ import annotations

from typing import Any, Mapping

from .errors import PlanError

MAX_TEXT = 4000

# field name -> (type check, required)
_COMMON = {"missing": list, "assumptions": list}
_FIELDS: dict[str, dict[str, Any]] = {
    "email": {"subject": str, "body": str, **_COMMON},
    "game": {"title": str, "premise": str, "players": int, "rules": list, "opening_scene": str,
             "improvise": bool, **_COMMON},
    "reservation": {"venue": str, "when": str, "party_size": (int, type(None)), "notes": str, **_COMMON},
}

SCHEMAS: dict[str, dict] = {
    "email": {"type": "object", "additionalProperties": False,
              "required": ["subject", "body", "missing", "assumptions"],
              "properties": {"subject": {"type": "string"}, "body": {"type": "string"},
                             "missing": {"type": "array", "items": {"type": "string"}},
                             "assumptions": {"type": "array", "items": {"type": "string"}}}},
    "game": {"type": "object", "additionalProperties": False,
             "required": ["title", "premise", "players", "rules", "opening_scene", "improvise",
                          "missing", "assumptions"],
             "properties": {"title": {"type": "string"}, "premise": {"type": "string"},
                            "players": {"type": "integer"},
                            "rules": {"type": "array", "items": {"type": "string"}},
                            "opening_scene": {"type": "string"}, "improvise": {"type": "boolean"},
                            "missing": {"type": "array", "items": {"type": "string"}},
                            "assumptions": {"type": "array", "items": {"type": "string"}}}},
    "reservation": {"type": "object", "additionalProperties": False,
                    "required": ["venue", "when", "party_size", "notes", "missing", "assumptions"],
                    "properties": {"venue": {"type": "string"}, "when": {"type": "string"},
                                   "party_size": {"type": ["integer", "null"]}, "notes": {"type": "string"},
                                   "missing": {"type": "array", "items": {"type": "string"}},
                                   "assumptions": {"type": "array", "items": {"type": "string"}}}},
}


def validate_output(task: str, data: Any) -> dict:
    if task not in _FIELDS:
        raise PlanError(f"unknown task {task!r}")
    if not isinstance(data, Mapping):
        raise PlanError("plan output must be an object")
    spec = _FIELDS[task]
    if set(data) != set(spec):
        raise PlanError(f"fields must be exactly {sorted(spec)}, got {sorted(data)}")
    for key, kind in spec.items():
        value = data[key]
        if isinstance(value, bool) and kind is int:
            raise PlanError(f"{key} must be an integer")
        if not isinstance(value, kind):
            raise PlanError(f"{key} has the wrong type")
        if isinstance(value, str) and (len(value) > MAX_TEXT or (key in ("subject", "body") and not value.strip())):
            raise PlanError(f"{key} is empty or too long")
        if isinstance(value, list):
            if len(value) > 20 or not all(isinstance(x, str) and len(x) <= 500 for x in value):
                raise PlanError(f"{key} must be a short list of short strings")
    if task == "game" and not 1 <= data["players"] <= 8:
        raise PlanError("players must be between 1 and 8")
    if task == "game" and not data["rules"]:
        raise PlanError("a game needs at least one rule")
    return dict(data)
