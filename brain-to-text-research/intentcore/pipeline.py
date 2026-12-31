"""The orchestrator: observation -> gate -> clarify or plan -> policy -> tool -> audit. Fails closed throughout."""
from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Any, Mapping

from .audit import NullAudit
from .errors import GateError, IntentCoreError, ObservationError
from .gate import action_confidence
from .observation import Observation, SlotObservation, one_hot
from .planner import PlanOutput, Planner
from .policy import Evidence, Policy
from .profile import UserProfile
from .tools import ToolResult
from .vocab import Vocabulary


class RunStatus(enum.Enum):
    DONE_DRAFT = "done_draft"
    NEEDS_CLARIFICATION = "needs_clarification"
    ABSTAINED = "abstained"
    BLOCKED = "blocked"
    FAILED = "failed"


@dataclass(frozen=True)
class Question:
    slot: str
    reason: str                 # "missing", "ambiguous" or "unclear"
    options: tuple[str, ...]
    text: str


@dataclass(frozen=True)
class Outcome:
    status: RunStatus
    task: str | None
    message: str
    questions: tuple[Question, ...] = ()
    artifact: ToolResult | None = None
    plan: PlanOutput | None = None
    concepts: Mapping[str, str] | None = None


def _question(slot: str, reason: str, options: tuple[str, ...]) -> Question:
    if reason == "ambiguous" and len(options) >= 2:
        text = f"Did you mean {', '.join(options[:-1])} or {options[-1]}?"
    else:
        text = f"Which {slot} do you mean? Options: {', '.join(options)}."
    return Question(slot, reason, options, text)


class IntentCore:
    """Wires the parts together. ``action_gate`` decides whether decoded concepts are trustworthy enough to act on.

    Concepts typed or clicked by a person are trusted. Decoded concepts need a calibrated ``action_gate``;
    without one the core abstains. ``candidate_gate`` (optional) only improves the options offered in questions.
    """

    def __init__(self, vocab: Vocabulary, action_gate: Any, planner: Planner, policy: Policy,
                 tools: Mapping[str, Any], profile: UserProfile, audit: Any = None, candidate_gate: Any = None,
                 style: Any = None):
        self.vocab, self.action_gate, self.planner, self.policy = vocab, action_gate, planner, policy
        self.tools, self.profile, self.audit = tools, profile, audit or NullAudit()
        self.candidate_gate, self.style = candidate_gate, style

    # ---- helpers -------------------------------------------------------------------------------
    def apply_answers(self, obs: Observation, answers: Mapping[str, str]) -> Observation:
        """Merge a person's typed or clicked answers into an observation. Answered slots become trusted."""
        slots = dict(obs.slots)
        for slot, value in answers.items():
            slots[slot] = one_hot(self.vocab, slot, value)
        merged = Observation(slots, obs.source, trusted_slots=obs.trusted_slots | frozenset(answers))
        merged.validate(self.vocab)
        return merged

    def _options(self, so: SlotObservation) -> tuple[str, ...]:
        if self.candidate_gate is not None:
            try:
                members = self.candidate_gate.prediction_set(so)
                if len(members) >= 2:
                    return members
            except GateError:
                pass
        return tuple(v for v, _ in so.ranked()[:3])

    def _finish(self, obs: Observation, outcome: Outcome, **extra) -> Outcome:
        slots = {s: {"top": so.top()[0], "top_prob": round(so.top()[1], 4), "trusted": obs.is_trusted(s)}
                 for s, so in obs.slots.items()}
        self.audit.write({
            "event": "run", "source": obs.source, "status": outcome.status.value, "task": outcome.task,
            "slots": slots, "generator": outcome.plan.generator if outcome.plan else None,
            "artifact": outcome.artifact.path if outcome.artifact else None,
            "message": outcome.message, **extra})
        return outcome

    def approve(self, outcome: Outcome) -> bool:
        """The user liked this draft: remember its style. Returns True if something was stored."""
        if self.style is None or outcome.status is not RunStatus.DONE_DRAFT or outcome.plan is None:
            return False
        stored = self.style.remember(outcome.task, outcome.concepts or {}, outcome.plan.data)
        self.audit.write({"event": "approve", "task": outcome.task, "stored": stored})
        return stored

    # ---- main entry ----------------------------------------------------------------------------
    def run(self, obs: Observation, confirmed: bool = False) -> Outcome:
        """``confirmed`` must come from a deliberate typed or clicked action, never from decoder output."""
        try:
            obs.validate(self.vocab)
        except ObservationError as exc:
            return self._finish(obs, Outcome(RunStatus.FAILED, None, f"invalid observation: {exc}"))
        if "task" not in obs.slots:
            q = _question("task", "missing", self.vocab.slot("task").values)
            return self._finish(obs, Outcome(RunStatus.NEEDS_CLARIFICATION, None,
                                             "I need to know what you want to do.", (q,)))
        task = obs.slots["task"].top()[0]
        spec = self.vocab.tasks[task]
        missing = [s for s in spec.required if s not in obs.slots]
        if missing:
            qs = tuple(_question(s, "missing", self.vocab.slot(s).values) for s in missing)
            return self._finish(obs, Outcome(RunStatus.NEEDS_CLARIFICATION, task,
                                             "I need a little more before acting.", qs))

        needed = ("task",) + spec.required
        untrusted = [s for s in needed if not obs.is_trusted(s)]
        confidence, tau = 1.0, None
        if untrusted:
            if self.action_gate is None:
                return self._finish(obs, Outcome(RunStatus.ABSTAINED, task,
                                                 "not acting: decoded input needs a calibrated gate"))
            confidence = action_confidence([obs.slots[s].top()[1] for s in untrusted])
            try:
                accepted = self.action_gate.accept(confidence)
            except GateError as exc:
                return self._finish(obs, Outcome(RunStatus.ABSTAINED, task, f"not acting: {exc}"))
            tau = self.action_gate.tau
            if not accepted:
                weakest = min(untrusted, key=lambda s: obs.slots[s].top()[1])
                q = _question(weakest, "ambiguous", self._options(obs.slots[weakest]))
                return self._finish(obs, Outcome(RunStatus.NEEDS_CLARIFICATION, task,
                                                 "I am not sure enough to act.", (q,)),
                                    action_confidence=round(confidence, 4), tau=tau)

        concepts = {s: obs.slots[s].top()[0] for s in spec.required}
        for s in spec.optional:    # optional concepts shape the content, so they must meet the same bar
            if s in obs.slots and (obs.is_trusted(s) or (tau is not None and obs.slots[s].top()[1] >= tau)):
                concepts[s] = obs.slots[s].top()[0]

        tool = self.tools.get(task)
        if tool is None:
            return self._finish(obs, Outcome(RunStatus.BLOCKED, task, f"no tool is registered for {task!r}"))
        evidence = Evidence(slots_confident=True, trusted_input=confirmed or not untrusted,
                            explicit_confirm=confirmed)
        verdict = self.policy.authorize(tool.risk, evidence)
        if not verdict.allowed:
            return self._finish(obs, Outcome(RunStatus.BLOCKED, task, f"blocked: {verdict.reason}"))
        try:
            plan = self.planner.plan(task, concepts, self.profile)
            artifact = tool.run(plan)
        except IntentCoreError as exc:
            return self._finish(obs, Outcome(RunStatus.FAILED, task, f"could not complete: {exc}"))
        msg = {"email": "Draft saved. Nothing was sent.", "game": "Game setup saved.",
               "reservation": "Reservation request saved. Nothing was booked."}.get(task, "Done.")
        return self._finish(obs, Outcome(RunStatus.DONE_DRAFT, task, msg, (), artifact, plan, concepts),
                            action_confidence=round(confidence, 4), tau=tau)
