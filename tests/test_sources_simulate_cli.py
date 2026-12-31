import contextlib
import io
import json
import os
import random
import tempfile
import unittest
from pathlib import Path

from intentcore import default_vocabulary
from intentcore.cli import main
from intentcore.errors import ObservationError, SourceError
from intentcore.simulate import run_simulation
from intentcore.sources import ManualSource, ReplaySource, SimulatedDecoder


class SourceTests(unittest.TestCase):
    def setUp(self):
        self.v = default_vocabulary()

    def test_manual_source_is_trusted_and_validated(self):
        obs = ManualSource(self.v, {"task": "game", "players": "two"}).read()
        self.assertTrue(obs.is_trusted("task"))
        with self.assertRaises(ObservationError):
            ManualSource(self.v, {"task": "nonsense"})

    def test_simulated_decoder_accuracy_grows_with_margin(self):
        def accuracy(margin):
            dec, rng, ok = SimulatedDecoder(self.v, margin, seed=1), random.Random(2), 0
            for _ in range(1500):
                truth = rng.choice(self.v.slot("theme").values)
                ok += dec.observe({"theme": truth}).slots["theme"].top()[0] == truth
            return ok / 1500
        low, mid, high = accuracy(0.5), accuracy(2.0), accuracy(4.0)
        self.assertLess(low, mid)
        self.assertLess(mid, high)
        self.assertGreater(high, 0.95)

    def test_simulated_observations_are_untrusted(self):
        obs = SimulatedDecoder(self.v, 2.0).observe({"task": "email"})
        self.assertFalse(obs.is_trusted("task"))

    def test_replay_source(self):
        with tempfile.TemporaryDirectory() as d:
            good, bad, junk = Path(d, "g.json"), Path(d, "b.json"), Path(d, "j.json")
            good.write_text(json.dumps([{"source": "replay", "slots": {"task": {"email": 0.9, "game": 0.1, "reservation": 0.0}}}]))
            bad.write_text(json.dumps([{"slots": {"task": {"teleport": 1.0}}}]))
            junk.write_text("not json")
            src = ReplaySource(self.v, good)
            self.assertEqual(src.read().slots["task"].top()[0], "email")
            with self.assertRaises(SourceError):
                src.read()                                           # exhausted
            for path in (bad, junk, Path(d, "missing.json")):
                with self.assertRaises(SourceError):
                    ReplaySource(self.v, path)


class SimulationTests(unittest.TestCase):
    def test_deterministic_for_a_seed(self):
        self.assertEqual(run_simulation(margin=3.0, n_trials=800, n_calibration=1000, seed=3),
                         run_simulation(margin=3.0, n_trials=800, n_calibration=1000, seed=3))

    def test_gate_controls_wrong_actions_and_beats_always_acting(self):
        r = run_simulation(margin=3.0, n_trials=4000, seed=0)
        self.assertGreater(r["gate_act_rate"], 0.3)
        self.assertLessEqual(r["wrong_given_acted"], 0.05 + 0.02)     # target 5%, small sampling slack
        self.assertLess(r["wrong_given_acted"], r["naive_wrong_action_rate"])

    def test_weak_decoder_is_never_acted_on(self):
        r = run_simulation(margin=1.0, n_trials=1500, seed=0)
        self.assertEqual(r["gate_act_rate"], 0.0)
        self.assertEqual(r["gate_ask_rate"], 1.0)


class CliTests(unittest.TestCase):
    def run_cli(self, *argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = main(list(argv))
        return code, buf.getvalue()

    def test_demo_with_typed_concepts(self):
        with tempfile.TemporaryDirectory() as d:
            code, out = self.run_cli("demo", "--concept", "task=email", "--concept", "recipient=boss",
                                     "--concept", "purpose=leave", "--out", d, "--audit", os.path.join(d, "a.jsonl"))
            self.assertEqual(code, 0)
            self.assertIn("Nothing was sent", out)
            self.assertTrue(Path(d, "a.jsonl").exists())

    def test_demo_asks_when_information_is_missing(self):
        with tempfile.TemporaryDirectory() as d:
            code, out = self.run_cli("demo", "--concept", "task=email", "--concept", "recipient=boss", "--out", d)
            self.assertEqual(code, 0)
            self.assertIn("purpose", out)

    def test_demo_with_a_good_simulated_decoder(self):
        with tempfile.TemporaryDirectory() as d:
            code, out = self.run_cli("demo", "--concept", "task=game", "--concept", "players=two",
                                     "--concept", "theme=fighting", "--margin", "5", "--out", d)
            self.assertEqual(code, 0)
            self.assertIn("done_draft", out)

    def test_bad_concept_syntax_exits(self):
        with self.assertRaises(SystemExit):
            self.run_cli("demo", "--concept", "oops")

    def test_simulate_prints_a_table(self):
        code, out = self.run_cli("simulate", "--margin", "3", "--trials", "600")
        self.assertEqual(code, 0)
        self.assertIn("wrong|acted", out)


if __name__ == "__main__":
    unittest.main()
