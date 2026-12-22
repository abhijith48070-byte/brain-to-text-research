"""Checks for BIT vocabulary and candidate decoding."""
import unittest
import numpy as np
from bit_transfer import BIT_VOCAB
from phoneme_decoder import PHONES, BOUND, BLANK, lexicon_decode

class BitTests(unittest.TestCase):
    def test_vocab_order(self):
        self.assertEqual(len(BIT_VOCAB),41)
        self.assertEqual(BIT_VOCAB[1:40],PHONES)
        self.assertEqual(BIT_VOCAB[40],"SIL")

    def test_nbest(self):
        k,ae,t=[PHONES.index(v) for v in ("K","AE","T")]
        trie={k:{ae:{t:{"end":[("cat",5.5),("kat",3.0)]}}}}
        ids=[k,BLANK,ae,BLANK,t,BLANK,BOUND]
        logits=np.full((len(ids),BLANK+1),-30.)
        for i,v in enumerate(ids):logits[i,v]=0
        out=lexicon_decode(logits,trie,{}, {},nbest=4)
        self.assertEqual(out[0]["text"],"cat")
        self.assertGreaterEqual(len(out),2)

if __name__=="__main__":unittest.main()
