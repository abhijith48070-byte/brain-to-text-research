import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

HAVE = all(importlib.util.find_spec(m) for m in ("mne", "sklearn", "pandas"))


@unittest.skipUnless(HAVE, "install mne, scikit-learn and pandas to run the bridge tests")
class BridgeTests(unittest.TestCase):
    def test_synthetic_data_has_the_dataset_shape(self):
        from bridge.synthetic import make_synthetic
        X, y, meta = make_synthetic(4, per_class_per_run=3, n_runs=6)
        self.assertEqual(X.shape[0], len(y))
        self.assertEqual((len(meta), sorted(set(y))), (X.shape[0], ["feet", "left_hand", "right_hand", "tongue"]))
        self.assertEqual(sorted(meta["session"].unique()), ["0train", "1test"])
        self.assertEqual(len(meta["run"].unique()), 6)

    def test_chain_actions_counts_are_exact(self):
        from bridge.experiment import chain_actions
        rng = np.random.default_rng(0)
        conf, ok = np.ones(12), np.ones(12, dtype=bool)
        out = chain_actions(conf, ok, 0.5, 3, rng)
        self.assertEqual((out["chains"], out["acted"], out["wrong"], out["observed_risk"]), (4, 4, 0, 0.0))
        out = chain_actions(np.full(12, 0.4), ok, 0.5, 3, rng)               # below the threshold: never acts
        self.assertEqual((out["acted"], out["observed_risk"]), (0, None))
        out = chain_actions(conf, np.zeros(12, dtype=bool), 0.5, 3, rng)       # always wrong: every action is wrong
        self.assertEqual((out["acted"], out["wrong"]), (4, 4))
        self.assertEqual(chain_actions(np.ones(2), np.ones(2, dtype=bool), 0.5, 3, rng)["chains"], 0)

    def test_deploy_and_calibrate(self):
        from bridge.experiment import calibrate, deploy
        conf = np.array([0.9, 0.8, 0.6, 0.5])
        ok = np.array([True, True, False, True])
        d = deploy(conf, ok, 0.7, 0.1, 0.1)
        self.assertEqual((d["acted"], d["observed_risk"], d["coverage"]), (2, 0.0, 0.5))
        self.assertTrue(d["promise_kept"])
        none = deploy(conf, ok, float("inf"), 0.1, 0.1)
        self.assertEqual((none["acted"], none["threshold"], none["promise_kept"]), (0, None, None))
        rng = np.random.default_rng(0)
        random_conf = rng.random(500)
        self.assertTrue(np.isinf(calibrate(random_conf, rng.random(500) < 0.5, 0.05, 0.1)))   # confidence means nothing

    def test_no_drift_the_gate_acts_and_keeps_its_promise(self):
        from bridge.experiment import subject_report
        from bridge.synthetic import make_synthetic
        for seed in range(3):
            X, y, meta = make_synthetic(2, strength=3.0, drift=0.0, seed=seed)
            r = subject_report(X, y, meta, target_risk=0.1, seed=seed)
            self.assertGreaterEqual(r["accuracy_day2"], 0.95)
            self.assertGreater(r["no_recalibration"]["coverage"], 0.9)
            self.assertLessEqual(r["no_recalibration"]["observed_risk"], 0.1)

    def test_drift_can_break_the_promise_and_recalibration_does_not(self):
        from bridge.experiment import subject_report
        from bridge.synthetic import make_synthetic
        broken = 0
        for seed in range(6):
            X, y, meta = make_synthetic(2, strength=3.0, drift=0.9, seed=seed)
            r = subject_report(X, y, meta, target_risk=0.1, seed=seed)
            self.assertGreaterEqual(r["accuracy_day1_cross_validated"], 0.95)
            self.assertLessEqual(r["accuracy_day2"], 0.65)                       # the decoder degrades on day 2
            broken += r["no_recalibration"]["promise_kept"] is False
            rec = r["with_recalibration"]
            self.assertTrue(rec["acted"] == 0 or rec["promise_kept"], msg=f"seed {seed}")
        self.assertGreaterEqual(broken, 1)                                       # without recalibration it can fail

    def test_summary_and_cli(self):
        from bridge.run import main
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "r.json"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = main(["--synthetic", "--subjects", "1", "2", "--classes", "2", "--out", str(out)])
            self.assertEqual(code, 0)
            text = buf.getvalue()
            self.assertIn("SYNTHETIC DATA", text)
            self.assertIn("people the gate acts for", text)
            self.assertEqual(set(json.loads(out.read_text())), {"1", "2"})

    def test_four_class_pipeline_runs(self):
        from bridge.experiment import subject_report
        from bridge.synthetic import make_synthetic
        X, y, meta = make_synthetic(4, strength=3.0, drift=0.2, seed=1)
        r = subject_report(X, y, meta, target_risk=0.2, seed=1)
        self.assertEqual((r["classes"], r["chance"]), (4, 0.25))


if __name__ == "__main__":
    unittest.main()
