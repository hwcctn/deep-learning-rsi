"""Check that the binary evaluator requires the joint XOR signal."""
import unittest

import numpy as np

from xor_model import BinaryMLP, D, predict


class BinaryMLPTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng([0, 1])
        x = rng.choice([-1.0, 1.0], size=(2560, D))
        y = (x[:, 8] != x[:, 41]).astype(int)
        self.model = BinaryMLP(x[:2048], y[:2048], seed=0)
        self.x, self.y = x[2048:], y[2048:]
        noise = np.setdiff1d(np.arange(D), [8, 41])
        self.both = np.sort(np.r_[8, 41, noise[:14]])
        self.one = np.sort(np.r_[8, noise[:15]])
        self.neither = noise[:16]

    def test_signal_requires_both_columns(self):
        for mask in (self.neither, self.one, self.both):
            with self.subTest(mask=mask.tolist()):
                pred = predict(self.model.fit(mask), self.x, mask)
                self.assertEqual(pred.shape, self.y.shape)
                self.assertTrue(np.isin(pred, [0, 1]).all())
                accuracy = (pred == self.y).mean()
                if np.array_equal(mask, self.both):
                    self.assertGreater(accuracy, 0.95)
                else:
                    self.assertLess(abs(accuracy - 0.5), 0.1)

    def test_retraining_has_no_memory(self):
        first = self.model.fit(self.both)
        self.model.fit(self.one)
        second = self.model.fit(self.both.tolist())
        for a, b in zip(first, second):
            self.assertEqual(a.dtype, np.float64)
            self.assertFalse(np.shares_memory(a, b))
            np.testing.assert_array_equal(a, b)

    def test_omitted_columns_cannot_change_predictions(self):
        params = self.model.fit(self.neither)
        modified = self.x.copy()
        modified[:, 8] *= -1
        np.testing.assert_array_equal(predict(params, self.x, self.neither),
                                      predict(params, modified, self.neither))

    def test_invalid_indices(self):
        for mask in ([], [1, 1], [-1, 0], [0, D], [1.5]):
            with self.subTest(mask=mask), self.assertRaises(ValueError):
                self.model.fit(mask)


if __name__ == "__main__":
    unittest.main()
