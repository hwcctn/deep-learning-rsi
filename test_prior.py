import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import prior
from audit_prior import contrast, validate
from controller import K, ROUNDS, POPULATION, search
from model import D, read_data, split
import numpy as np


class PriorTests(unittest.TestCase):
    def test_weight_mass_and_ranking(self):
        top = np.arange(D - K, D)
        u = prior.initial_weights("uniform", top)
        p = prior.initial_weights("prior", top)
        np.testing.assert_array_equal(u, np.full(D, 0.25))
        np.testing.assert_array_equal(p[top], np.full(K, 0.625))
        self.assertTrue(np.all(p[:D-K] == 0.125))
        self.assertEqual(u.sum(), p.sum())

    def test_original_controller_agreement(self):
        for policy in prior.POLICIES:
            old = list(search(3, policy, sum))
            new = list(prior.trajectory(3, "uniform_" + policy, np.arange(K), sum))
            self.assertEqual(new, [dict(r, start="uniform") for r in old])

    def test_paired_starts_and_budget(self):
        for start in prior.STARTS:
            frozen, adaptive = [list(prior.trajectory(42, start + "_" + policy,
                                                     np.arange(K), sum))
                                for policy in prior.POLICIES]
            for key in ("masks", "correct", "before"):
                self.assertEqual(frozen[0][key], adaptive[0][key])
            self.assertTrue(all(r["after"] == frozen[0]["before"] for r in frozen))
            self.assertNotEqual(adaptive[1]["masks"], frozen[1]["masks"])
            for rows in (frozen, adaptive):
                self.assertEqual(len(rows), ROUNDS)
                for r in rows:
                    self.assertEqual(len(r["masks"]), POPULATION)
                    self.assertTrue(all(len(set(m)) == K for m in r["masks"]))

    def test_ranking_only_sees_training_rows(self):
        x, y = read_data("train")
        tr, va = split(y, 7)
        with TemporaryDirectory() as temp, \
                patch.object(prior, "read_data", wraps=read_data) as loader, \
                patch.object(prior, "anova", wraps=prior.anova) as rank, \
                patch.object(prior.Evaluator, "fit", return_value=None), \
                patch.object(prior, "predict", return_value=np.zeros(len(va))):
            path = Path(temp) / "search"
            prior.select(path, [7])
            loader.assert_called_once_with("train")
            self.assertEqual(rank.call_count, 1)
            np.testing.assert_array_equal(rank.call_args.args[0], x[tr])
            np.testing.assert_array_equal(rank.call_args.args[1], y[tr])
            self.assertFalse((path / "summary.csv").exists())
            with self.assertRaises(FileExistsError):
                prior.select(path, [7])
            (path / "choices.json").write_text(json.dumps({}))
            with patch.object(prior, "evaluate") as evaluate:
                with self.assertRaisesRegex(ValueError, "Search records changed"):
                    prior.evaluate_selected(path)
                evaluate.assert_not_called()

    def test_contrasts_use_seed_pairs(self):
        scores = {(s, "prior_" + mode): dict(test_correct=n, n_test=20)
                  for s, pair in [(3, (12, 13)), (8, (16, 12))]
                  for mode, n in zip(prior.POLICIES, pair)}
        self.assertEqual(contrast([8, 3], scores, "prior"), [-20.0, 5.0])

    def test_published_log_and_uniform_controls(self):
        validate(prior.ROOT / "results_prior", prior.ROOT / "results")


if __name__ == "__main__":
    unittest.main()
