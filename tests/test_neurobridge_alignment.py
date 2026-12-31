import unittest
import numpy as np
from neurobridge.alignment.data import PairedEmbeddings, group_split
from neurobridge.alignment.metrics import retrieval_metrics
from neurobridge.alignment.model import fit_ridge, predict_ridge

class AlignmentTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.x = rng.normal(size=(18, 6)).astype('float32')
        transform = rng.normal(size=(6, 4)).astype('float32')
        self.y = (self.x @ transform).astype('float32')
        self.groups = np.array(['s1'] * 6 + ['s2'] * 6 + ['s3'] * 6)
        self.data = PairedEmbeddings(self.x, self.y, self.groups, np.array([str(i) for i in range(18)]))

    def test_group_split_has_no_leakage(self):
        tr, va, te = group_split(self.data, 's2', 's3')
        self.assertEqual(set(self.groups[tr]), {'s1'})
        self.assertEqual(set(self.groups[va]), {'s2'})
        self.assertEqual(set(self.groups[te]), {'s3'})

    def test_ridge_shapes(self):
        w = fit_ridge(self.x[:6], self.y[:6])
        self.assertEqual(predict_ridge(self.x[6:8], w).shape, (2, 4))

    def test_retrieval_metrics(self):
        result = retrieval_metrics(self.y, self.y)
        self.assertEqual(result['recall_at_1'], 1.0)
        self.assertEqual(result['median_rank'], 1.0)

    def test_group_overlap_rejected(self):
        with self.assertRaises(ValueError):
            group_split(self.data, 's2', 's2')

if __name__ == '__main__':
    unittest.main()
