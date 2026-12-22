"""Offline checks for the dashboard's data and optional drafting service."""
import io
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch
import dashboard_server

class DashboardTests(unittest.TestCase):
    def test_export_consistency(self):
        path = Path(__file__).parent / "dashboard" / "neural-data.js"
        raw = path.read_text().removeprefix("window.NEURAL_DATA = ").strip().removesuffix(";")
        data = json.loads(raw)
        self.assertEqual(len(data["trials"]), 49)
        self.assertEqual(len(data["words"]), 7)
        correct = 0
        for trial in data["trials"]:
            self.assertEqual(len(trial["signal"]), 25)
            self.assertTrue(all(len(row) == 128 for row in trial["signal"]))
            self.assertEqual(len(trial["scores"]), 7)
            self.assertEqual(trial["prediction"], data["words"][max(range(7), key=trial["scores"].__getitem__)])
            correct += trial["prediction"] == trial["reference"]
        self.assertAlmostEqual(correct / 49, data["accuracy"])

    def request(self, body):
        handler = object.__new__(dashboard_server.Handler)
        handler.path = "/api/draft"
        handler.headers = {"Content-Length": str(len(body))}
        handler.rfile = io.BytesIO(body)
        replies = []
        handler.reply = lambda status, payload: replies.append((status, payload))
        handler.do_POST()
        return replies[0]

    def test_missing_key(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(self.request(b'{"concepts":["email"]}')[0], 503)

    def test_invalid_input(self):
        self.assertEqual(self.request(b'{"concepts":42}')[0], 400)

    def test_draft(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY":"test"}), patch.object(dashboard_server, "draft_email", return_value="Draft text") as draft:
            status, response = self.request(b'{"concepts":["email","professor"]}')
            self.assertEqual(status, 200)
            self.assertEqual(response["draft"], "Draft text")
            draft.assert_called_once()

if __name__ == "__main__":
    unittest.main()
