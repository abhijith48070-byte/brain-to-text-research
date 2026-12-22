"""Synthetic checks for the transfer model and paired comparison."""
import unittest
import numpy as np
import torch
from transfer_phoneme import TransferDecoder, session_stats, normalize
from compare_transfer import compare

class TransferTests(unittest.TestCase):
    def test_valid_outputs_ignore_batch_padding(self):
        torch.manual_seed(2)
        model=TransferDecoder(8,32).eval()
        x=torch.randn(1,15,8)
        batch=torch.cat([torch.cat([x,torch.zeros(1,5,8)],1),torch.randn(1,20,8)],0)
        with torch.no_grad():
            a,la=model(x,torch.tensor([15]))
            b,lb=model(batch,torch.tensor([15,20]))
        self.assertEqual(int(la[0]),8)
        self.assertTrue(torch.allclose(a[:,0],b[:int(lb[0]),0],atol=2e-5))

    def test_session_normalization(self):
        rng=np.random.default_rng(5)
        items=[(rng.normal(size=(20,4)).astype("float32"),"text",1,[1])]
        mu,sd=session_stats(items)
        normalize(items,mu,sd)
        self.assertTrue(np.allclose(items[0][0].mean(0),0,atol=1e-6))
        self.assertTrue(np.allclose(items[0][0].std(0),1,atol=1e-6))

    def test_paired_comparison(self):
        def report(pred):
            return {"examples":[{"reference":"one two","prediction":pred}],
                    "shuffled_baseline":{"word_error_rate":1.}}
        r=compare(report("one"),report("one two"))
        self.assertEqual(r["previous_wer"],.5)
        self.assertEqual(r["transfer_wer"],0.)
        self.assertEqual(r["delta_wer"],-.5)

if __name__=="__main__": unittest.main()
