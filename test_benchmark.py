import unittest
import numpy as np
import benchmark as b


class ProtocolTests(unittest.TestCase):
    def test_table(self):
        X, y = b.load()
        self.assertEqual(X.shape, (768, 8))
        self.assertEqual(y.sum(), 268)
        self.assertEqual((X[:, 0] == 0).sum(), 111)
        np.testing.assert_array_equal(np.isnan(X).sum(axis=0), [0, 5, 35, 227, 374, 11, 0, 0])

    def test_partition(self):
        X, y = b.load()
        seen = np.zeros(len(y))
        for train, test in b.splits(X, y):
            self.assertFalse(set(train) & set(test))
            seen[test] += 1
        np.testing.assert_array_equal(seen, np.ones(len(y)))

    def test_held_out_values_do_not_change_medians(self):
        fit = b.pipeline(b.models()["Logistic"]).fit([[1], [3], [np.nan], [5]], [0, 1, 0, 1])
        fit.predict([[1e6], [np.nan]])
        self.assertEqual(fit[0].statistics_[0], 3)

    def test_split_seed_changes_partition_only(self):
        X, y = b.load()
        original = [test.tolist() for _, test in b.splits(X, y)]
        changed = [test.tolist() for _, test in b.splits(X, y, 101)]
        self.assertNotEqual(original, changed)
        self.assertEqual(sorted(i for fold in changed for i in fold), list(range(len(y))))
        self.assertEqual(b.models()["Forest"].random_state, b.SEED)

    def test_paired_auc_matches_published_partition(self):
        logit, forest, delta = b.paired_auc(*b.load(), 42)
        self.assertEqual(f"{logit:.4f}", "0.8348")
        self.assertEqual(f"{forest:.4f}", "0.8236")
        self.assertAlmostEqual(delta, logit - forest)

    def test_counts(self):
        self.assertEqual(b.scores([0, 0, 1, 1], np.array([.1, .6, .3, .5]))[3:], [1, 1, 1, 1])

    def test_training_medians_do_not_depend_on_outcome(self):
        # The same training measurements have two different label assignments.
        X = np.array([[1.], [2.], [8.], [10.], [np.nan], [np.nan]])
        for labels in ([0, 0, 1, 1, 0, 1], [1, 0, 1, 0, 0, 1]):
            with self.subTest(labels=labels):
                fit = b.pipeline(b.models()["Logistic"]).fit(X, labels)
                imputed = fit[0].transform(X)
                np.testing.assert_array_equal(imputed[-2:, 0], [5., 5.])
