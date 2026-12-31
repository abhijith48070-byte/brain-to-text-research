import math
import random
import unittest

from intentcore import ConformalGate, RiskControlledGate, ThresholdGate, default_vocabulary
from intentcore.errors import GateError
from intentcore.gate import Status, action_confidence, clopper_pearson_upper, conformal_threshold
from intentcore.observation import SlotObservation
from intentcore.sources import SimulatedDecoder


def calibration_data(decoder, slot, n, rng):
    values = decoder.vocab.slot(slot).values
    labels = [rng.choice(values) for _ in range(n)]
    return [decoder.slot_probs(slot, lab) for lab in labels], labels


class ConformalTests(unittest.TestCase):
    def test_threshold_matches_hand_computation(self):
        scores = [i / 10 for i in range(1, 10)]               # n = 9
        self.assertEqual(conformal_threshold(scores, 0.2), 0.8)   # ceil(10 * 0.8) = 8th smallest
        self.assertTrue(math.isinf(conformal_threshold(scores, 0.05)))  # k = 10 > n
        self.assertTrue(math.isinf(conformal_threshold([], 0.1)))

    def test_coverage_on_exchangeable_data(self):
        v, rng = default_vocabulary(), random.Random(1)
        dec = SimulatedDecoder(v, margin=2.5, seed=2)
        gate = ConformalGate(alpha=0.1)
        probs, labels = calibration_data(dec, "recipient", 500, rng)
        gate.fit("recipient", probs, labels)
        covered = 0
        for _ in range(3000):
            truth = rng.choice(v.slot("recipient").values)
            so = SlotObservation("recipient", dec.slot_probs("recipient", truth))
            covered += truth in gate.prediction_set(so)
        self.assertGreaterEqual(covered / 3000, 0.88)

    def test_fails_closed_without_calibration(self):
        gate = ConformalGate()
        with self.assertRaises(GateError):
            gate.decide(SlotObservation("task", {"email": 1.0}))
        with self.assertRaises(GateError):
            gate.fit("task", [{"email": 1.0}], ["email"])       # too few examples

    def test_statuses(self):
        v, rng = default_vocabulary(), random.Random(3)
        dec = SimulatedDecoder(v, margin=3.0, seed=4)
        gate = ConformalGate(alpha=0.1)
        gate.fit("task", *calibration_data(dec, "task", 400, rng))
        sure = SlotObservation("task", {"email": 0.98, "game": 0.01, "reservation": 0.01})
        unsure = SlotObservation("task", {"email": 0.34, "game": 0.33, "reservation": 0.33})
        self.assertEqual(gate.decide(sure).status, Status.CONFIDENT)
        self.assertNotEqual(gate.decide(unsure).status, Status.CONFIDENT)   # flat: empty or ambiguous, never confident

    def test_adaptive_update_tracks_coverage_under_drift(self):
        v = default_vocabulary()

        def coverage(gamma):
            rng = random.Random(5)
            good, bad = SimulatedDecoder(v, 3.0, seed=6), SimulatedDecoder(v, 1.0, seed=7)
            gate = ConformalGate(alpha=0.1, adaptive_gamma=gamma)
            gate.fit("recipient", *calibration_data(good, "recipient", 500, rng))
            hits = 0
            for _ in range(4000):                              # the decoder degrades after calibration
                truth = rng.choice(v.slot("recipient").values)
                so = SlotObservation("recipient", bad.slot_probs("recipient", truth))
                hits += truth in gate.prediction_set(so)
                gate.feedback(so, truth)
            return hits / 4000
        static, adaptive = coverage(0.0), coverage(0.02)
        self.assertLess(static, 0.80)                          # drift breaks the static guarantee
        self.assertGreater(adaptive, static + 0.05)            # the adaptive update recovers part of it


class RiskControlTests(unittest.TestCase):
    def test_clopper_pearson_matches_closed_form(self):
        self.assertAlmostEqual(clopper_pearson_upper(0, 50, 0.1), 1 - 0.1 ** (1 / 50), places=4)
        self.assertEqual(clopper_pearson_upper(5, 5, 0.1), 1.0)
        self.assertLess(clopper_pearson_upper(2, 100, 0.1), clopper_pearson_upper(4, 100, 0.1))

    def test_guarantee_holds_across_repeated_calibrations(self):
        target, delta, ok = 0.05, 0.1, 0
        for seed in range(12):
            rng = random.Random(seed)
            conf = [rng.random() ** 0.3 for _ in range(1500)]      # skewed toward high confidence
            gate = RiskControlledGate(target, delta)
            gate.fit(conf, [rng.random() < c for c in conf])
            if gate.tau == math.inf:
                ok += 1
                continue
            fresh = [rng.random() ** 0.3 for _ in range(20000)]
            accepted = [rng.random() < c for c in fresh if c >= gate.tau]
            ok += (1 - sum(accepted) / len(accepted)) <= target
        self.assertGreaterEqual(ok, 11)                         # at least 1 - delta, with slack for 12 trials

    def test_poor_decoder_never_acts(self):
        rng = random.Random(0)
        conf = [rng.random() for _ in range(1000)]
        gate = RiskControlledGate()
        gate.fit(conf, [rng.random() < 0.5 for _ in conf])      # confidence carries no information
        self.assertTrue(math.isinf(gate.tau))
        self.assertFalse(gate.accept(1.0))

    def test_requires_calibration_and_enough_trials(self):
        with self.assertRaises(GateError):
            RiskControlledGate().accept(0.99)
        with self.assertRaises(GateError):
            RiskControlledGate().fit([0.9] * 10, [True] * 10)
        with self.assertRaises(GateError):
            RiskControlledGate().fit([0.9] * 200, [True] * 199)

    def test_action_confidence_is_the_weakest_concept(self):
        self.assertEqual(action_confidence([0.9, 0.6, 0.8]), 0.6)
        self.assertEqual(action_confidence([]), 1.0)

    def test_threshold_gate(self):
        gate = ThresholdGate(min_confidence=0.8)
        self.assertEqual(gate.decide(SlotObservation("t", {"a": 0.9, "b": 0.1})).status, Status.CONFIDENT)
        d = gate.decide(SlotObservation("t", {"a": 0.55, "b": 0.4, "c": 0.05}))
        self.assertEqual((d.status, d.candidates), (Status.AMBIGUOUS, ("a", "b")))


if __name__ == "__main__":
    unittest.main()
