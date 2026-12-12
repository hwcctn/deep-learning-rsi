import unittest
from unittest.mock import patch

import numpy as np

from controller import K, MODES, POPULATION, ROUNDS, sample, search, update
from model import D, Evaluator, predict, read_data, split


class LoopTests(unittest.TestCase):
    def test_partition(self):
        _, y = read_data("train")
        a, b = split(y, 0)
        self.assertEqual((len(a), len(b)), (3060, 763))
        self.assertEqual(len(set(a) | set(b)), len(y))
        self.assertFalse(set(a) & set(b))

    def test_feedback_intervention(self):
        # Same old state and same random numbers. Only the ranking changes.
        old = np.full(D, K / D)
        masks = sample(old, 0, 1)
        scores = np.arange(POPULATION)
        for mode, expected in (("adaptive", False), ("frozen", True)):
            a, *_ = update(old, masks, scores, mode, 0, 1)
            b, *_ = update(old, masks, scores[::-1], mode, 0, 1)
            self.assertEqual(np.array_equal(sample(a, 0, 2), sample(b, 0, 2)), expected)

    def test_score_permutation(self):
        old = np.full(D, K / D)
        scores = np.arange(POPULATION)
        _, feedback, _ = update(old, sample(old, 0, 1), scores, "shuffled", 0, 1)
        np.testing.assert_array_equal(np.sort(feedback), scores)
        self.assertFalse(np.array_equal(feedback, scores))

    def test_ties_and_budget(self):
        for mode in MODES:
            log = list(search(42, mode, lambda _: 1))
            self.assertEqual(len(log), ROUNDS)
            for r in log:
                self.assertEqual(len(r["masks"]), POPULATION)
                self.assertEqual(r["best_mask"], log[0]["masks"][0])
                self.assertEqual(r["elite"], [0, 1])
                self.assertTrue(all(len(set(f)) == len(f) == K for f in r["masks"]))
                self.assertTrue(all(0.02 <= v <= 0.98 for v in r["after"]))

    def test_no_warm_start(self):
        x, y = read_data("train")
        m = Evaluator(x[:512], y[:512], 1)
        f = np.arange(K)
        before = predict(m.fit(f), x, f)
        m.fit(f + K)
        np.testing.assert_array_equal(before, predict(m.fit(f), x, f))

    def test_search_never_loads_test(self):
        import tempfile
        from pathlib import Path
        import run
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(run, "read_data", wraps=read_data) as loader, \
                    patch.object(run.Evaluator, "fit", return_value=None), \
                    patch.object(run, "predict", return_value=np.zeros(763)):
                run.select(Path(directory), [0])
                loader.assert_called_once_with("train")


if __name__ == "__main__":
    unittest.main()
