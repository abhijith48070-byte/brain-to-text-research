"""Small synthetic checks for the general-text decoder."""
import unittest
import numpy as np
import torch
from general_decoder import GeneralDecoder, CHARS, BLANK, greedy, make_lm, beam_decode
from phoneme_decoder import PHONES, BOUND, BLANK as PHONE_BLANK, lexicon_decode

class GeneralTests(unittest.TestCase):
    def test_padding_invariance(self):
        torch.manual_seed(1)
        model=GeneralDecoder(8,32).eval()
        x=torch.randn(1,12,8)
        padded=torch.cat([torch.cat([x,torch.zeros(1,4,8)],1),torch.randn(1,16,8)],0)
        with torch.no_grad():
            a=model(x,torch.tensor([12]))[:,0]
            b=model(padded,torch.tensor([12,16]))[:12,0]
        self.assertTrue(torch.allclose(a,b,atol=2e-5))

    def test_character_collapse(self):
        ids=[CHARS.index("a"),CHARS.index("a"),BLANK,CHARS.index("a"),CHARS.index("b")]
        logits=torch.full((len(ids),1,BLANK+1),-30.)
        for i,t in enumerate(ids): logits[i,0,t]=0
        self.assertEqual(greedy(logits,[len(ids)]),["aab"])
        self.assertEqual(beam_decode(logits[:,0].numpy(),make_lm(["aab"])),"aab")

    def test_phoneme_lexicon(self):
        k,ae,t=[PHONES.index(v) for v in ["K","AE","T"]]
        trie={k:{ae:{t:{"end":[("cat",5.5)]}}}}
        ids=[k,PHONE_BLANK,ae,PHONE_BLANK,t,PHONE_BLANK,BOUND]
        logits=np.full((len(ids),PHONE_BLANK+1),-30.)
        for i,token in enumerate(ids): logits[i,token]=0.
        self.assertEqual(lexicon_decode(logits,trie,{},{}),"cat")

if __name__=="__main__": unittest.main()
