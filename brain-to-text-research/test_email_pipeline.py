import json
from pathlib import Path
import random
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from email_pipeline import draft_issues, extract, process, template
from email_demo_server import make_server
from evaluate_email import corrupt, evaluate, replay

ROOT = Path(__file__).resolve().parent


class EmailPipelineTests(unittest.TestCase):
    def test_clean_fixtures(self):
        cases = json.loads((ROOT/"fixtures/email_intents.json").read_text())
        for case in cases:
            with self.subTest(case=case["instruction"]):
                result = process(case["instruction"])
                self.assertEqual(result["status"], case["status"])
                if case["expected"]:
                    self.assertEqual(result["fields"], case["expected"])
                    self.assertIn("[Your name]", result["draft"])
                else:
                    self.assertIsNone(result["draft"])

    def test_negation_and_conflict(self):
        for text in ("Do not email the professor about availability",
                     "Email the professor and manager about a meeting"):
            self.assertEqual(extract(text)["status"], "clarify")

    def test_noisy_evaluation_is_repeatable(self):
        cases = json.loads((ROOT/"fixtures/email_intents.json").read_text())
        self.assertEqual(corrupt("email professor", .5, random.Random(3)),
                         corrupt("email professor", .5, random.Random(3)))
        self.assertEqual(evaluate(cases, .3), evaluate(cases, .3))

    def test_local_drafter_only_called_for_ready_input(self):
        calls = []
        def draft(fields):
            calls.append(fields)
            return template(fields)
        self.assertIsNone(process("email professor", draft)["draft"])
        self.assertEqual(process("email professor ask availability", draft)["backend"], "local_model")
        self.assertEqual(len(calls), 1)

    def test_invented_details_fall_back(self):
        result = process("email professor ask availability",
                         lambda fields: "Subject: Meeting\nDear Professor, Tuesday at 2 PM.")
        self.assertEqual(result["backend"], "template_fallback")
        self.assertNotIn("Tuesday", result["draft"])
        self.assertTrue(draft_issues("Subject: Meeting\nDear Professor, Tuesday at 2 PM.", result["fields"]))

    def test_recorded_replay(self):
        result = replay(ROOT/"results/refined_resume/evaluation.json")
        self.assertEqual(result["trials"], 105)
        self.assertEqual(sum(result["status_counts"].values()), 105)


class EmailServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = make_server(0)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def post(self, body):
        req = Request(self.url+"/api/preview", data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=5) as response:
            return json.load(response)

    def test_typed_and_recorded_preview(self):
        r = self.post({"source": "typed", "text": "email professor ask availability"})
        self.assertEqual(r["status"], "ready")
        self.assertIn("available", r["draft"])
        r = self.post({"source": "recorded", "trial": 0})
        self.assertEqual(r["source"], "recorded")

    def test_invalid_trial(self):
        with self.assertRaises(HTTPError) as e:
            self.post({"source": "recorded", "trial": -1})
        self.assertEqual(e.exception.code, 400)


if __name__ == "__main__":
    unittest.main()
