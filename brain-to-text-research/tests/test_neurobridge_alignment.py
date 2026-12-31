import unittest
import numpy as np
from neurobridge.alignment.data import PairedEmbeddings, group_split
from neurobridge.alignment.metrics import retrieval_metrics
from neurobridge.alignment.model import fit_ridge, predict_ridge, fit_contrastive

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

    def test_pair_id_reuse_across_groups_rejected(self):
        pair_ids = np.array([f'p{i}' for i in range(18)])
        pair_ids[6] = pair_ids[0]
        with self.assertRaisesRegex(ValueError, 'stimulus leakage'):
            PairedEmbeddings(self.x, self.y, self.groups, pair_ids)


    def test_ridge_dual_solution_handles_more_features_than_trials(self):
        rng = np.random.default_rng(11)
        x = rng.normal(size=(8, 40))
        y = rng.normal(size=(8, 5))
        weights = fit_ridge(x, y, alpha=0.5)
        self.assertEqual(predict_ridge(x, weights).shape, (8, 5))
        self.assertTrue(np.isfinite(weights).all())

    def test_contrastive_model_selects_epoch_using_validation_only(self):
        rng = np.random.default_rng(12)
        x = rng.normal(size=(12, 5)).astype('float32')
        transform = rng.normal(size=(5, 4)).astype('float32')
        y = (x @ transform).astype('float32')
        model = fit_contrastive(x[:8], y[:8], validation_x=x[8:], validation_y=y[8:],
                                epochs=3, batch_size=4, hidden_dim=8, patience=2, seed=4)
        self.assertGreaterEqual(model.selected_epoch_, 1)
        self.assertLessEqual(model.selected_epoch_, 3)
        self.assertIsNotNone(model.validation_mrr_)

    def test_ridge_rejects_nonpositive_alpha(self):
        with self.assertRaises(ValueError):
            fit_ridge(self.x, self.y, alpha=0)

    def test_retrieval_metrics_do_not_mutate_inputs(self):
        predicted = self.y.copy()
        targets = self.y.copy()
        before_p, before_t = predicted.copy(), targets.copy()
        retrieval_metrics(predicted, targets)
        np.testing.assert_array_equal(predicted, before_p)
        np.testing.assert_array_equal(targets, before_t)

if __name__ == '__main__':
    unittest.main()
