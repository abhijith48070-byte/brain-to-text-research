import unittest

import numpy as np

from phoneme_decoder import BLANK, BOUND, lexicon_decode
from tuned_lexicon import tuned_decode
from refine_decode import predictions


class RefinementTests(unittest.TestCase):
    def test_default_decoder_matches_original(self):
        trie = {0: {1: {"end": [("ab", 5.)]}}, 2: {"end": [("c", 5.)]}}
        logp = np.full((6, BLANK + 1), -20., dtype=np.float32)
        for i, token in enumerate([0, 1, BLANK, BOUND, 2, BLANK]):
            logp[i, token] = 0.
        words, pairs = {"ab": 2, "c": 2}, {"<s> ab": 2, "ab c": 1}
        a = lexicon_decode(logp, trie, words, pairs, nbest=3)
        b = tuned_decode(logp, trie, words, pairs, nbest=3)
        self.assertEqual([c["text"] for c in a], [c["text"] for c in b])
        np.testing.assert_allclose([c["score"] for c in a], [c["score"] for c in b], rtol=1e-5)

    def test_language_weight_changes_ranking(self):
        rows = [{"candidates": [{"text": "a", "score": 0., "lm_logprob": -10., "lm_tokens": 1},
                                {"text": "b", "score": -1., "lm_logprob": -1., "lm_tokens": 1}]}]
        self.assertEqual(predictions(rows, 0., 0.), ["a"])
        self.assertEqual(predictions(rows, .3, 0.), ["b"])


if __name__ == "__main__":
    unittest.main()
