import os
import unittest
from unittest.mock import patch
import numpy as np
from decoder import metrics
from rescore import beam_decode, language_model
from demo import draft_email

class PrototypeTests(unittest.TestCase):
    def test_metrics(self):
        m=metrics(["hello world"],["hello"])
        self.assertEqual(m["word_error_rate"],0.5)

    def test_ctc_repeat_and_blank(self):
        vocab=["a","b"]
        # Most likely path is a, blank, a, b.
        probs=np.array([[.98,.01,.01],[.01,.01,.98],[.98,.01,.01],[.01,.98,.01]])
        lm=language_model(["a a b"],vocab)
        self.assertEqual(beam_decode(np.log(probs),vocab,lm,weight=0),"a a b")

    def test_no_key_no_network(self):
        with patch.dict(os.environ,{},clear=True):
            with self.assertRaises(ValueError):
                draft_email("write an email","","unused")

if __name__=="__main__":
    unittest.main()
