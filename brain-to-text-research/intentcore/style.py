"""Style memory: the assistant learns how this user writes from drafts the user approved.

Stored locally as JSON lines. Examples are only ever used to match tone and phrasing, and the grounding check still
rejects any facts that leak from an old draft into a new one. Nothing is stored until the user approves a draft.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

MAX_CHARS = 800


class StyleMemory:
    def __init__(self, path: str | Path, max_items: int = 200):
        self.path, self.max_items = Path(path), max_items

    def _load(self) -> list[dict]:
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                continue            # a corrupt line never breaks drafting
        return out

    def remember(self, task: str, concepts: Mapping[str, str], data: Mapping) -> bool:
        if task != "email":
            return False
        items = self._load()
        items.append({"task": task, "recipient": concepts.get("recipient", ""), "purpose": concepts.get("purpose", ""),
                      "subject": str(data["subject"])[:MAX_CHARS], "body": str(data["body"])[:MAX_CHARS]})
        items = items[-self.max_items:]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text("\n".join(json.dumps(i, sort_keys=True) for i in items) + "\n", encoding="utf-8")
        tmp.replace(self.path)
        return True

    def examples(self, task: str, concepts: Mapping[str, str], k: int = 2) -> list[dict]:
        pool = [i for i in self._load() if i.get("task") == task]
        def score(i):
            return (i.get("recipient") == concepts.get("recipient"), i.get("purpose") == concepts.get("purpose"))
        ranked = sorted(reversed(pool), key=score, reverse=True)      # most recent first within equal scores
        return [{"subject": i["subject"], "body": i["body"]} for i in ranked[:k]]
