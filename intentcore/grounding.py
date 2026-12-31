"""Fact-grounding check for generated text.

A draft may only state what the concepts, the user's profile and a short list of safe phrases support. Anything else
(dates, numbers, contact details, names, medical details, promises) is a violation. This is deliberately strict: a
rejected model draft falls back to the offline template, which is always safe.
"""
from __future__ import annotations

import re
from typing import Any, Mapping

MONTHS = ("january", "february", "march", "april", "june", "july", "august", "september", "sept", "october",
          "november", "december")
WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
RELATIVE = ("today", "tomorrow", "tonight", "yesterday", "next week", "next month", "this week", "this weekend",
            "weekend", "next monday", "next friday")
MEDICAL = ("fever", "flu", "covid", "cold", "infection", "surgery", "doctor", "hospital", "diagnosis", "diagnosed",
           "migraine", "cancer", "pregnant", "pregnancy", "medication", "prescription", "symptoms", "vomiting",
           "injury", "injured", "mental health", "depression", "anxiety")
COMMITMENTS = ("i promise", "i guarantee", "guarantee", "i will pay", "i will work from home", "i will make up",
               "i will compensate", "i will be back", "i will return on")
TITLES = {"Dear", "Hi", "Hello", "Ms", "Mr", "Mrs", "Dr", "Prof", "Professor", "Sir", "Madam", "I", "Mx"}
# Words that are routinely capitalised in emails and are not names.
COMMON_CAPS = {"Request", "Leave", "Thank", "Thanks", "You", "Your", "Regards", "Sincerely", "Best", "Kind", "Warm",
               "Yours", "Cheers", "Please", "Application", "Extension", "Meeting", "Apology", "Sorry", "Update",
               "Notice", "Reservation", "Booking", "Table", "Manager", "Team", "Management", "Department"}
CHECKED_TASKS = ("email", "reservation")


def _texts(task: str, data: Mapping[str, Any]) -> list[tuple[str, bool]]:
    """(text, check_names). Subject lines are Title Case by convention, so names are not checked there."""
    if task == "email":
        return [(data["subject"], False), (data["body"], True)]
    if task == "reservation":
        return [(data["notes"], True)]
    return []


def _context_strings(context: Any) -> list[str]:
    if isinstance(context, str):
        return [context]
    if isinstance(context, Mapping):
        return [s for v in context.values() for s in _context_strings(v)]
    if isinstance(context, (list, tuple)):
        return [s for v in context for s in _context_strings(v)]
    return []


def check_grounding(task: str, data: Mapping[str, Any], concepts: Mapping[str, str], context: Mapping[str, Any]
                    ) -> list[str]:
    """Return a list of violations (empty means the draft is grounded)."""
    if task not in CHECKED_TASKS:
        return []
    allowed_text = " ".join(_context_strings(context))
    allowed_digits = set(re.findall(r"\d+", allowed_text))
    allowed_names = set(re.findall(r"[A-Za-z]+", allowed_text)) | TITLES
    allowed_words = {v.lower() for v in concepts.values()}
    if concepts.get("state"):
        allowed_words.add("today")      # a present-tense state ("I am unwell today") is supported by the concept
    missing = [m.lower() for m in data.get("missing", [])]
    violations: list[str] = []
    for raw, check_names in _texts(task, data):
        for ph in re.findall(r"\[([^\]]+)\]", raw):
            p = ph.lower()
            if not any(p in m or m in p for m in missing):
                violations.append(f"placeholder [{ph}] is not listed as missing")
        text = re.sub(r"\[[^\]]*\]", " ", raw)
        low = text.lower()
        for number in re.findall(r"\d+", text):
            if number not in allowed_digits:
                violations.append(f"unsupported number {number!r}")
        if re.search(r"@|https?://|www\.", text):
            violations.append("unsupported contact detail")
        for word in MONTHS + WEEKDAYS:
            if re.search(rf"\b{word}\b", low):
                violations.append(f"unsupported date reference {word!r}")
        for phrase in RELATIVE:
            if re.search(rf"\b{phrase}\b", low) and phrase not in allowed_words:
                violations.append(f"unsupported time reference {phrase!r}")
        for term in MEDICAL:
            if re.search(rf"\b{term}\b", low):
                violations.append(f"unsupported medical detail {term!r}")
        for phrase in COMMITMENTS:
            if phrase in low:
                violations.append(f"unsupported commitment {phrase!r}")
        if not check_names:
            continue
        lower_tokens = set(re.findall(r"\b[a-z]+\b", text))
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
            for token in re.findall(r"[A-Za-z']+", sentence)[1:]:
                word = token.split("'")[0]                       # "I'm" is the word "I"
                if (word[:1].isupper() and not word.isupper() and word not in allowed_names
                        and word not in COMMON_CAPS and word.lower() not in allowed_words
                        and word.lower() not in lower_tokens):
                    violations.append(f"unsupported name {word!r}")
    if task == "email" and data.get("missing") and not re.search(r"\[[^\]]+\]", data["body"]):
        violations.append("details listed as missing are not marked with [placeholders] in the text")
    return sorted(set(violations))
