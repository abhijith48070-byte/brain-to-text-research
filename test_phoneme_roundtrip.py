import unittest

import numpy as np

from phoneme_lexicon import BLANK, PHONES, pronunciations, BOUND
from phoneme_roundtrip import synthesize, viterbi_targets


class RoundtripTests(unittest.TestCase):
    def test_ctc_forced_alignment_repeated_phone_needs_blank(self):
        target = [1, 1]
        symbols = [1, BLANK, 1, BLANK]
        logp = np.full((len(symbols), BLANK+1), -20., dtype=np.float32)
        for t, token in enumerate(symbols):
            logp[t, token] = 0.
        self.assertEqual(viterbi_targets(logp, target), [0, None, 1, None])

    def test_synthetic_features_are_deterministic_and_shaped(self):
        pron = pronunciations()
        from phoneme_roundtrip import phone_sequence
        text, target = phone_sequence("I am ready", pron)
        catalog = {
            "patches": {int(p): np.ones((4,512),dtype=np.float32)*p for p in set(target)},
            "durations": {int(p): np.array([1,2],dtype=np.int32) for p in set(target)}
        }
        a = synthesize(text, catalog, pron, seed=3, noise=0.)
        b = synthesize(text, catalog, pron, seed=3, noise=0.)
        np.testing.assert_array_equal(a[1], b[1])
        self.assertEqual(a[1].shape[1], 512)
        self.assertEqual(a[1].shape[0] % 5, 0)

    def test_unknown_name_is_reported(self):
        pron = pronunciations()
        target = [int(BOUND), *range(len(PHONES))]
        catalog = {"patches": {p: np.zeros((1,512),np.float32) for p in target},
                   "durations": {p: np.ones(1,np.int32) for p in target}}
        with self.assertRaisesRegex(ValueError, "qzzxyv"):
            synthesize("I am Qzzxyv", catalog, pron)


if __name__ == "__main__":
    unittest.main()
