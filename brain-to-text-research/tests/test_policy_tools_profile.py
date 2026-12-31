import json
import tempfile
import unittest
from pathlib import Path

from intentcore.planner import PlanOutput
from intentcore.policy import Evidence, Policy, Risk
from intentcore.profile import Contact, UserProfile
from intentcore.tools import default_tools


class PolicyTests(unittest.TestCase):
    def test_default_deny_without_confident_concepts(self):
        v = Policy().authorize(Risk.DRAFT, Evidence(slots_confident=False, trusted_input=False))
        self.assertFalse(v.allowed)

    def test_drafts_allowed_when_confident(self):
        self.assertTrue(Policy().authorize(Risk.DRAFT, Evidence(True, False)).allowed)

    def test_send_needs_explicit_confirmation(self):
        p = Policy()
        self.assertFalse(p.authorize(Risk.SEND, Evidence(True, True)).allowed)
        self.assertTrue(p.authorize(Risk.SEND, Evidence(True, True, explicit_confirm=True)).allowed)

    def test_decoded_signal_alone_never_authorises_spending(self):
        p = Policy()
        for risk in (Risk.SPEND, Risk.IRREVERSIBLE):
            self.assertFalse(p.authorize(risk, Evidence(True, False, explicit_confirm=True)).allowed)
            self.assertTrue(p.authorize(risk, Evidence(True, True, explicit_confirm=True)).allowed)


class ToolTests(unittest.TestCase):
    def test_email_tool_writes_unsent_draft_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as d:
            tool = default_tools(d)["email"]
            plan = PlanOutput("email", {"subject": "S", "body": "B", "missing": [], "assumptions": []}, "template")
            a, b = tool.run(plan), tool.run(plan)
            self.assertNotEqual(a.path, b.path)
            record = json.loads(Path(a.path).read_text())
            self.assertEqual(record["status"], "draft_not_sent")
            self.assertTrue(a.dry_run)
            self.assertEqual(a.preview, "Subject: S\n\nB")

    def test_every_tool_is_draft_level(self):
        with tempfile.TemporaryDirectory() as d:
            for tool in default_tools(d).values():
                self.assertEqual(tool.risk, Risk.DRAFT)


class ProfileTests(unittest.TestCase):
    def test_context_contains_only_what_the_task_needs(self):
        p = UserProfile("Sam", contacts={"boss": Contact("Ms. Rao"), "professor": Contact("Prof. Iyer")})
        ctx = p.context_for("email", {"recipient": "boss"})
        self.assertEqual(ctx["recipient"]["name"], "Ms. Rao")
        self.assertNotIn("Iyer", json.dumps(ctx))
        self.assertNotIn("recipient", p.context_for("game", {}))

    def test_validation(self):
        with self.assertRaises(ValueError):
            UserProfile("")
        with self.assertRaises(ValueError):
            UserProfile("Sam", tone="rude")

    def test_round_trip_from_dict(self):
        p = UserProfile.from_dict({"name": "Sam", "tone": "casual", "contacts": {"boss": {"name": "B", "title": "CEO"}}})
        self.assertEqual(p.contacts["boss"].title, "CEO")


if __name__ == "__main__":
    unittest.main()
