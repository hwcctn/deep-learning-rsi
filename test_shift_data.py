"""Check validation pairing, noise isolation and prediction reuse."""
import unittest
from unittest.mock import call, patch

import quota as q
from shift_data import CONDITIONS, FLIPS, SIZES, Scorer, validation
import numpy as np


class ShiftDataTests(unittest.TestCase):
    def test_nested_prefixes_and_original_split(self):
        self.assertEqual(CONDITIONS, ((128, 0), (128, 20), (512, 0),
                                      (512, 20), (1024, 0), (1024, 20)))
        for seed in (300, 400):
            for task in q.TASKS:
                with self.subTest(seed=seed, task=task):
                    x, labels = validation(seed, task)
                    self.assertEqual(x.shape, (1024, 64))
                    self.assertTrue(np.isin(x, [-1, 1]).all())
                    vx, vy = q.data(seed, task, "val")
                    np.testing.assert_array_equal(x[:512], vx)
                    np.testing.assert_array_equal(labels[512, 0], vy)
                    self.assertEqual(set(labels), set(CONDITIONS))
                    for n, f in CONDITIONS:
                        y = labels[n, f]
                        self.assertEqual(y.shape, (n,))
                        self.assertTrue(np.issubdtype(y.dtype, np.integer))
                        self.assertTrue(np.isin(y, [0, 1]).all())
                        np.testing.assert_array_equal(y, labels[1024, f][:n])

    def test_noise_stream_shared_across_tasks_and_sizes(self):
        for seed in (303, 412):
            a, xor = validation(seed, "xor")
            b, vote = validation(seed, "vote")
            np.testing.assert_array_equal(a, b)
            expected = np.random.default_rng([seed, 15]).random(1024) < 0.2
            for n in SIZES:
                for labels in (xor, vote):
                    np.testing.assert_array_equal(labels[n, 0] != labels[n, 20], expected[:n])

    def test_same_clean_scores_as_original_and_current_condition_only(self):
        seed = 400
        for task in q.TASKS:
            scorer = Scorer(seed, task)
            model = q.BinaryMLP(*q.data(seed, task, "train"), seed)
            vx, vy = q.data(seed, task, "val")
            full, labels = validation(seed, task)
            for mask in (np.arange(q.K), np.arange(q.K, 2 * q.K)):
                params = model.fit(mask)
                original = int((q.predict(params, vx, mask) == vy).sum())
                self.assertEqual(scorer.score(mask, 512, 0), original)
                predictions = q.predict(params, full, mask)
                for n, f in CONDITIONS:
                    result = scorer.score(mask.tolist(), n, f)
                    self.assertIs(type(result), int)
                    self.assertEqual(result, int((predictions[:n] == labels[n, f]).sum()))
            self.assertEqual((scorer.fits, scorer.queries), (2, 14))

    def test_cache_requires_matching_order_seed_and_task(self):
        mask = np.arange(q.K)
        with patch.object(q, "predict", wraps=q.predict) as predict:
            scorer = Scorer(401, "vote")
            for n, f in reversed(CONDITIONS):
                scorer.score(mask, n, f)
            self.assertEqual(predict.call_count, 1)
            scorer.score(mask[::-1], 128, 0)
            scorer.score(mask + 1, 128, 0)
            self.assertEqual((scorer.fits, scorer.queries), (3, 8))
            for seed, task in ((401, "xor"), (402, "vote")):
                other = Scorer(seed, task)
                other.score(mask, 128, 0)
                self.assertEqual((other.fits, other.queries), (1, 1))
            self.assertEqual(predict.call_count, 5)

    def test_no_test_access_and_invalid_queries(self):
        seed = 431
        with patch.object(q, "data", wraps=q.data) as data, \
                patch.object(np.random, "default_rng", wraps=np.random.default_rng) as rng:
            scorer = Scorer(seed, "xor")
            mask = np.arange(q.K)
            for f in FLIPS:
                scorer.score(mask, 1024, f)
            for n, f in ((512, 10), (64, 0), (2048, 20)):
                with self.assertRaises(ValueError):
                    scorer.score(mask, n, f)
            with self.assertRaises(ValueError):
                scorer.score(mask.astype(float), 512, 0)
            self.assertEqual((scorer.fits, scorer.queries), (1, 2))
            data.assert_called_once_with(seed, "xor", "train")
            self.assertNotIn(call([seed, q.STREAMS["test"]]), rng.call_args_list)


if __name__ == "__main__":
    unittest.main()
