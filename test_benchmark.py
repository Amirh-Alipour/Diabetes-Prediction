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
