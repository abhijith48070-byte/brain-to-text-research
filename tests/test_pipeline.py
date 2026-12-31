import json
import tempfile
import unittest
from pathlib import Path

from intentcore import Observation, RunStatus, observation_from_concepts
from intentcore.errors import PlanError
from intentcore.observation import SlotObservation
from intentcore.policy import Risk

from .helpers import make_core, peaked


class FakeTool:
    kind, risk = "email", Risk.SEND

    def run(self, plan):
        from intentcore.tools import ToolResult
        return ToolResult(True, "email", "x", "sent?", dry_run=False)


class BrokenPlanner:
    def plan(self, *a, **k):
        raise PlanError("boom")


def decoded(vocab, conf=0.95, **truth):
    return Observation({s: peaked(vocab, s, v, conf) for s, v in truth.items()}, "decoder")


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def test_typed_concepts_produce_a_draft_and_an_audit_entry_without_personal_data(self):
        core, vocab, log = make_core(self.tmp, tau=None)
        obs = observation_from_concepts(vocab, {"task": "email", "recipient": "boss", "purpose": "leave", "state": "sick"})
        out = core.run(obs)
        self.assertEqual(out.status, RunStatus.DONE_DRAFT)
        self.assertTrue(Path(out.artifact.path).exists())
        self.assertIn("Ms. Rao", out.artifact.preview)
        text = (self.tmp / "audit.jsonl").read_text()
        self.assertNotIn("Ms. Rao", text)
        entry = log.read()[0]
        self.assertEqual((entry["status"], entry["task"]), ("done_draft", "email"))

    def test_decoded_input_without_a_gate_abstains(self):
        core, vocab, _ = make_core(self.tmp, tau=None)
        out = core.run(decoded(vocab, task="email", recipient="boss", purpose="leave"))
        self.assertEqual(out.status, RunStatus.ABSTAINED)
        self.assertIsNone(out.artifact)

    def test_uncalibrated_gate_abstains(self):
        from intentcore import RiskControlledGate
        core, vocab, _ = make_core(self.tmp, tau=None)
        core.action_gate = RiskControlledGate()
        out = core.run(decoded(vocab, task="email", recipient="boss", purpose="leave"))
        self.assertEqual(out.status, RunStatus.ABSTAINED)

    def test_confident_decoded_input_acts(self):
        core, vocab, _ = make_core(self.tmp, tau=0.9)
        out = core.run(decoded(vocab, 0.97, task="game", players="two", theme="fighting"))
        self.assertEqual((out.status, out.task), (RunStatus.DONE_DRAFT, "game"))
        self.assertEqual(out.plan.data["players"], 2)

    def test_weak_concept_triggers_one_question_about_the_weakest_slot(self):
        core, vocab, _ = make_core(self.tmp, tau=0.9)
        obs = Observation({"task": peaked(vocab, "task", "email", 0.97),
                           "recipient": peaked(vocab, "recipient", "boss", 0.55),
                           "purpose": peaked(vocab, "purpose", "leave", 0.95)}, "decoder")
        out = core.run(obs)
        self.assertEqual(out.status, RunStatus.NEEDS_CLARIFICATION)
        self.assertEqual([q.slot for q in out.questions], ["recipient"])
        self.assertIn("boss", out.questions[0].options)
        self.assertLessEqual(len(out.questions[0].options), 3)
        self.assertIsNone(out.artifact)
        # the person answers; the answered slot becomes trusted and the rest stays gated
        merged = core.apply_answers(obs, {"recipient": "professor"})
        self.assertTrue(merged.is_trusted("recipient"))
        self.assertFalse(merged.is_trusted("purpose"))
        self.assertEqual(core.run(merged).status, RunStatus.DONE_DRAFT)

    def test_missing_required_slot_and_missing_task_ask(self):
        core, vocab, _ = make_core(self.tmp)
        out = core.run(observation_from_concepts(vocab, {"task": "email", "recipient": "boss"}))
        self.assertEqual((out.status, [q.slot for q in out.questions]), (RunStatus.NEEDS_CLARIFICATION, ["purpose"]))
        out = core.run(observation_from_concepts(vocab, {"purpose": "leave"}))
        self.assertEqual([q.slot for q in out.questions], ["task"])

    def test_invalid_observation_fails_safely(self):
        core, vocab, _ = make_core(self.tmp)
        bad = Observation({"task": SlotObservation("task", {"email": 0.5, "teleport": 0.5})}, "decoder")
        self.assertEqual(core.run(bad).status, RunStatus.FAILED)

    def test_optional_concepts_must_meet_the_same_bar(self):
        core, vocab, _ = make_core(self.tmp, tau=0.9)
        weak_state = Observation({"task": peaked(vocab, "task", "email", 0.97),
                                  "recipient": peaked(vocab, "recipient", "boss", 0.96),
                                  "purpose": peaked(vocab, "purpose", "leave", 0.96),
                                  "state": peaked(vocab, "state", "sick", 0.55)}, "decoder")
        out = core.run(weak_state)
        self.assertEqual(out.status, RunStatus.DONE_DRAFT)
        self.assertNotIn("unwell", out.artifact.preview)          # an uncertain 'sick' is never asserted
        strong_state = Observation({**weak_state.slots, "state": peaked(vocab, "state", "sick", 0.96)}, "decoder")
        self.assertIn("unwell", core.run(strong_state).artifact.preview)

    def test_policy_blocks_higher_risk_actions_without_confirmation(self):
        core, vocab, _ = make_core(self.tmp, tools={"email": FakeTool()})
        obs = observation_from_concepts(vocab, {"task": "email", "recipient": "boss", "purpose": "leave"})
        self.assertEqual(core.run(obs).status, RunStatus.BLOCKED)
        self.assertEqual(core.run(obs, confirmed=True).status, RunStatus.DONE_DRAFT)

    def test_missing_tool_blocks(self):
        core, vocab, _ = make_core(self.tmp, tools={})
        out = core.run(observation_from_concepts(vocab, {"task": "email", "recipient": "boss", "purpose": "leave"}))
        self.assertEqual(out.status, RunStatus.BLOCKED)

    def test_planner_failure_is_reported_not_raised(self):
        core, vocab, _ = make_core(self.tmp, planner=BrokenPlanner())
        out = core.run(observation_from_concepts(vocab, {"task": "email", "recipient": "boss", "purpose": "leave"}))
        self.assertEqual(out.status, RunStatus.FAILED)
        self.assertIsNone(out.artifact)

    def test_nothing_is_sent_anywhere(self):
        core, vocab, _ = make_core(self.tmp)
        out = core.run(observation_from_concepts(vocab, {"task": "email", "recipient": "boss", "purpose": "leave"}))
        record = json.loads(Path(out.artifact.path).read_text())
        self.assertEqual(record["status"], "draft_not_sent")
        self.assertIn("Nothing was sent", out.message)


if __name__ == "__main__":
    unittest.main()
