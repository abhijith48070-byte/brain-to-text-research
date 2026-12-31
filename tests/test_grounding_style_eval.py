import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from intentcore import LLMPlanner, RunStatus, StyleMemory, TemplatePlanner, observation_from_concepts
from intentcore.cli import main
from intentcore.evaluate import combinations, evaluate_planner
from intentcore.grounding import check_grounding
from intentcore.llm import FakeClient
from intentcore.profile import EXAMPLE_PROFILE
from intentcore.vocab import default_vocabulary

from .helpers import make_core

CTX = EXAMPLE_PROFILE.context_for("email", {"recipient": "boss"})
CONCEPTS = {"recipient": "boss", "purpose": "leave", "state": "sick"}


def email(body, subject="Leave request", missing=()):
    return {"subject": subject, "body": body, "missing": list(missing), "assumptions": []}


class GroundingTests(unittest.TestCase):
    def check(self, body, missing=(), concepts=CONCEPTS):
        return check_grounding("email", email(body, missing=missing), concepts, CTX)

    def test_grounded_draft_passes(self):
        body = "Dear Ms. Rao,\n\nI would like to request leave for [dates of leave] because I am unwell.\n\nBest regards,\nAlex"
        self.assertEqual(self.check(body, ["dates of leave"]), [])

    def test_invented_facts_are_caught(self):
        cases = {
            "I need leave on 14 March.": "march",
            "I need leave next Friday.": "friday",
            "Please call me on 555 0123.": "number",
            "I have the flu and a fever.": "medical",
            "I promise to make up the hours.": "commitment",
            "I am seeing Doctor Shah tomorrow.": "tomorrow",
            "Reach me at alex@example.com.": "contact",
            "I will hand over to Priya before leaving.": "name",
        }
        for body, kind in cases.items():
            self.assertTrue(self.check("Dear Ms. Rao,\n\n" + body), msg=f"{kind}: {body}")

    def test_ordinary_capitalisation_is_not_mistaken_for_a_name(self):
        ok_subject = check_grounding("email", email("Dear Ms. Rao,\n\nI am unwell.", subject="Leave Request"), CONCEPTS, CTX)
        self.assertEqual(ok_subject, [])
        for body in ("Thank You for your understanding.", "I hope so, and I'm unwell today if needed.".replace(" today", ""),
                     "Please contact HR about the Leave Request.", "Kind Regards,\nAlex"):
            self.assertEqual(self.check("Dear Ms. Rao,\n\n" + body), [], msg=body)
        self.assertTrue(self.check("Dear Ms. Rao,\n\nI will join Zoom later."))
        self.assertTrue(self.check("Dear Ms. Rao,\n\nPlease ask Priya to cover."))

    def test_today_is_allowed_only_with_a_present_state(self):
        body = "Dear Ms. Rao,\n\nI am unwell today."
        self.assertEqual(self.check(body), [])                                        # state=sick is in the concepts
        self.assertTrue(self.check(body, concepts={"recipient": "boss", "purpose": "leave"}))
        self.assertTrue(self.check("Dear Ms. Rao,\n\nI am unwell tomorrow."))

    def test_missing_details_must_be_marked_in_the_text(self):
        unmarked = "Dear Ms. Rao,\n\nI will be unable to attend work. I request sick leave during this period."
        problems = self.check(unmarked, missing=["specific dates for leave", "duration of leave"])
        self.assertTrue(any("placeholder" in p for p in problems))
        marked = "Dear Ms. Rao,\n\nI request sick leave for [specific dates for leave]."
        self.assertEqual(self.check(marked, missing=["specific dates for leave"]), [])

    def test_placeholders_must_be_declared_missing(self):
        self.assertTrue(self.check("Leave for [some dates].", missing=["dates of leave"]))
        self.assertEqual(self.check("Leave for [dates of leave].", missing=["dates of leave"]), [])

    def test_numbers_from_the_profile_are_allowed(self):
        ctx = {"signature": "Alex, ext 204"}
        self.assertEqual(check_grounding("email", email("Hello.\n\nAlex, ext 204"), CONCEPTS, ctx), [])

    def test_tasks_without_free_text_are_not_checked(self):
        self.assertEqual(check_grounding("game", {"anything": 1}, {}, {}), [])


class LLMGroundingTests(unittest.TestCase):
    def test_hallucinated_draft_is_rejected_then_retried(self):
        bad = email("Dear Ms. Rao,\n\nI need leave on 14 March with a fever.")
        good = email("Dear Ms. Rao,\n\nI would like leave for [dates of leave].", missing=["dates of leave"])
        client = FakeClient([bad, good])
        out = LLMPlanner(client).plan("email", {"recipient": "boss", "purpose": "leave"}, EXAMPLE_PROFILE)
        self.assertEqual(out.generator, "llm")
        self.assertIn("ungrounded", client.calls[1]["user"])

    def test_persistent_hallucination_falls_back_to_the_safe_template(self):
        bad = email("Dear Ms. Rao,\n\nI have covid and will return on Monday 3 June.")
        out = LLMPlanner(FakeClient([bad, bad])).plan("email", {"recipient": "boss", "purpose": "leave"}, EXAMPLE_PROFILE)
        self.assertEqual(out.generator, "template_fallback")
        self.assertEqual(check_grounding("email", out.data, {"recipient": "boss", "purpose": "leave"}, CTX), [])


class RejectionReportTests(unittest.TestCase):
    def test_fallback_keeps_the_rejected_draft_and_reasons(self):
        bad = email("Dear Ms. Rao,\n\nI will return on 3 June.")
        out = LLMPlanner(FakeClient([bad, bad])).plan("email", {"recipient": "boss", "purpose": "leave"}, EXAMPLE_PROFILE)
        self.assertEqual(out.generator, "template_fallback")
        self.assertEqual(out.rejected["body"], bad["body"])
        self.assertTrue(any("number" in p or "june" in p for p in out.problems))

    def test_evaluation_reports_why_drafts_were_rejected(self):
        class AlwaysBad:
            def complete_json(self, **kw):
                return email("Dear Ms. Rao,\n\nI will return on 3 June.")
        r = evaluate_planner(LLMPlanner(AlwaysBad()), EXAMPLE_PROFILE, tasks=["email"], limit=8)
        self.assertEqual(r["fallback_rate"], 1.0)
        self.assertTrue(r["rejection_reasons"])
        self.assertIsNotNone(r["review_sample"][0]["rejected"])


class StyleTests(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.path = Path(self._t.name) / "style.jsonl"
        self.addCleanup(self._t.cleanup)

    def test_remember_and_retrieve_prefers_matching_recipient_and_purpose(self):
        mem = StyleMemory(self.path)
        mem.remember("email", {"recipient": "friend", "purpose": "thanks"}, {"subject": "A", "body": "friend thanks"})
        mem.remember("email", {"recipient": "boss", "purpose": "leave"}, {"subject": "B", "body": "boss leave"})
        mem.remember("email", {"recipient": "boss", "purpose": "meeting"}, {"subject": "C", "body": "boss meeting"})
        got = mem.examples("email", {"recipient": "boss", "purpose": "leave"}, k=2)
        self.assertEqual([g["subject"] for g in got], ["B", "C"])

    def test_cap_and_corrupt_lines_and_non_email(self):
        mem = StyleMemory(self.path, max_items=3)
        for i in range(6):
            mem.remember("email", {"recipient": "boss"}, {"subject": str(i), "body": "b"})
        self.path.write_text(self.path.read_text() + "not json\n")
        got = mem.examples("email", {"recipient": "boss"}, k=10)
        self.assertEqual(sorted(g["subject"] for g in got), ["3", "4", "5"])
        self.assertFalse(mem.remember("game", {}, {}))

    def test_examples_reach_the_prompt_as_data_and_cannot_leak_facts(self):
        mem = StyleMemory(self.path)
        mem.remember("email", {"recipient": "boss", "purpose": "leave"},
                     {"subject": "Leave", "body": "Hi Ms. Rao, off on 3 May for surgery.\nCheers, A"})
        leaky = email("Dear Ms. Rao,\n\nSame as last time: off on 3 May.")
        clean = email("Dear Ms. Rao,\n\nI would like leave for [dates of leave].", missing=["dates of leave"])
        client = FakeClient([leaky, clean])
        out = LLMPlanner(client, style=mem).plan("email", {"recipient": "boss", "purpose": "leave"}, EXAMPLE_PROFILE)
        self.assertIn("style_examples", json.loads(client.calls[0]["user"]))
        self.assertEqual(out.generator, "llm")
        self.assertNotIn("3 May", out.data["body"])            # the leaked date was rejected by the grounding check

    def test_nothing_is_remembered_until_approval(self):
        mem = StyleMemory(self.path)
        core, vocab, _ = make_core(Path(self._t.name))
        core.style = mem
        outcome = core.run(observation_from_concepts(vocab, {"task": "email", "recipient": "boss", "purpose": "leave"}))
        self.assertEqual(outcome.status, RunStatus.DONE_DRAFT)
        self.assertFalse(self.path.exists())
        self.assertTrue(core.approve(outcome))
        self.assertEqual(len(mem.examples("email", {"recipient": "boss", "purpose": "leave"})), 1)
        failed = core.run(observation_from_concepts(vocab, {"task": "email"}))
        self.assertFalse(core.approve(failed))


class EvaluationTests(unittest.TestCase):
    def test_every_combination_is_enumerated(self):
        v = default_vocabulary()
        self.assertEqual(len(list(combinations(v, "email"))), 4 * 5 * 5)       # recipient x purpose x (state or none)
        self.assertEqual(len(list(combinations(v, "reservation"))), 9)

    def test_template_baseline_is_clean(self):
        r = evaluate_planner(TemplatePlanner(), EXAMPLE_PROFILE)
        self.assertEqual((r["errors"], r["drafts_with_violations"], r["fallback_rate"]), ([], 0, 0.0))
        self.assertEqual(r["completed"], r["cases"])
        self.assertLessEqual(len(r["review_sample"]), 10)

    def test_evaluation_detects_a_bad_planner(self):
        class Hallucinator:
            def plan(self, task, concepts, profile):
                from intentcore.planner import PlanOutput
                if task != "email":
                    return TemplatePlanner().plan(task, concepts, profile)
                return PlanOutput(task, email("Dear Ms. Rao,\n\nSee you on 3 June."), "llm")
        r = evaluate_planner(Hallucinator(), EXAMPLE_PROFILE, tasks=["email"], limit=20)
        self.assertEqual(r["drafts_with_violations"], 20)
        self.assertTrue(r["violations"])

    def test_cli_evaluate_writes_a_report(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "report.json"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = main(["evaluate", "--limit", "30", "--out", str(out)])
            self.assertEqual(code, 0)
            self.assertIn("review_sample", json.loads(out.read_text()))


if __name__ == "__main__":
    unittest.main()
