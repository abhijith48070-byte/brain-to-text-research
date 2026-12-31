"""Tools perform the action. In version 0 every tool writes a local draft file and never contacts anyone."""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from .errors import ToolError
from .planner import PlanOutput
from .policy import Risk


@dataclass(frozen=True)
class ToolResult:
    ok: bool
    kind: str
    path: str
    preview: str
    dry_run: bool = True


class _FileTool:
    kind = ""
    status = ""
    risk = Risk.DRAFT

    def __init__(self, out_dir: str | Path):
        self.out_dir = Path(out_dir)

    def _render(self, data: dict) -> str:
        return json.dumps(data, indent=2)

    def run(self, plan: PlanOutput) -> ToolResult:
        try:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            stem = f"{self.kind}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
            record = {"status": self.status, "generated_by": plan.generator, **plan.data}
            if plan.note:
                record["note"] = plan.note
            path = self.out_dir / f"{stem}.json"
            with open(path, "x", encoding="utf-8") as f:     # "x": never overwrite
                json.dump(record, f, indent=2)
            return ToolResult(True, self.kind, str(path), self._render(plan.data))
        except OSError as exc:
            raise ToolError(f"could not write {self.kind} draft: {exc}") from exc


class EmailDraftTool(_FileTool):
    kind, status = "email", "draft_not_sent"

    def _render(self, data: dict) -> str:
        return f"Subject: {data['subject']}\n\n{data['body']}"


class GameSetupTool(_FileTool):
    kind, status = "game", "spec_not_started"


class ReservationRequestTool(_FileTool):
    kind, status = "reservation", "request_not_booked"


def default_tools(out_dir: str | Path) -> dict[str, _FileTool]:
    return {"email": EmailDraftTool(out_dir), "game": GameSetupTool(out_dir),
            "reservation": ReservationRequestTool(out_dir)}
