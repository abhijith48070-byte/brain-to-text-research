import unittest

from intentcore import default_vocabulary
from intentcore.errors import IntentCoreError, ObservationError
from intentcore.observation import Observation, SlotObservation, observation_from_concepts, one_hot
from intentcore.vocab import Slot, TaskSpec, Vocabulary


class VocabTests(unittest.TestCase):
    def test_default_vocabulary_is_consistent(self):
        v = default_vocabulary()
        self.assertEqual(set(v.slot("task").values), set(v.tasks))

    def test_task_values_must_match_specs(self):
        with self.assertRaises(IntentCoreError):
            Vocabulary({"task": Slot("task", ("a", "b"))}, {"a": TaskSpec(())})

    def test_unknown_slot_reference_is_rejected(self):
        with self.assertRaises(IntentCoreError):
            Vocabulary({"task": Slot("task", ("a",))}, {"a": TaskSpec(("nope",))})

    def test_duplicate_values_rejected(self):
        with self.assertRaises(ValueError):
            Slot("x", ("a", "a"))


class ObservationTests(unittest.TestCase):
    def setUp(self):
        self.v = default_vocabulary()

    def test_probabilities_are_normalised_and_ranked_deterministically(self):
        so = SlotObservation("task", {"email": 0.5, "game": 0.5, "reservation": 0.0})
        self.assertEqual(so.ranked()[0][0], "email")          # tie breaks alphabetically
        self.assertAlmostEqual(sum(so.probs.values()), 1.0)

    def test_bad_probabilities_rejected(self):
        for bad in ({"a": -0.1, "b": 1.1}, {"a": float("nan"), "b": 1.0}, {"a": 0.2, "b": 0.2}, {}, {"a": True, "b": 0.0}):
            with self.assertRaises(ObservationError, msg=str(bad)):
                SlotObservation("x", bad)

    def test_values_outside_vocabulary_rejected(self):
        obs = Observation({"task": SlotObservation("task", {"email": 0.5, "teleport": 0.5})}, "decoder")
        with self.assertRaises(ObservationError):
            obs.validate(self.v)

    def test_unknown_slot_rejected(self):
        obs = Observation({"colour": SlotObservation("colour", {"red": 1.0})}, "decoder")
        with self.assertRaises(ObservationError):
            obs.validate(self.v)

    def test_one_hot_and_manual_are_trusted(self):
        obs = observation_from_concepts(self.v, {"task": "email", "recipient": "boss"})
        self.assertTrue(obs.is_trusted("task"))
        self.assertEqual(one_hot(self.v, "task", "game").top(), ("game", 1.0))
        with self.assertRaises(ObservationError):
            one_hot(self.v, "task", "nonsense")


if __name__ == "__main__":
    unittest.main()
