"""Interventions, data separation and independent checks for the transfer experiment."""
import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
import shutil

import quota as q
import xor
import checkpoints
from audit_quota import verify
from plot_quota import read_counts
import numpy as np


class TransferTests(unittest.TestCase):
    def test_task_splits_and_labels(self):
        self.assertFalse(set(q.DEV) & set(q.HELD))
        self.assertFalse((set(q.HELD) | set(q.DEV)) & set(range(50)))
        for seed in [100, 201]:
            x, y = q.data(seed, "xor", "train")
            v, w = q.data(seed, "vote", "train")
            u, z = xor.dataset(seed, "train")
            np.testing.assert_array_equal(x, v)
            np.testing.assert_array_equal(x, u)
            np.testing.assert_array_equal(y, z)
            votes = (v[:, q.targets(seed, "vote")] == 1).sum(axis=1)
            np.testing.assert_array_equal(w, votes >= 5)

    def test_pairing_with_previous_controller(self):
        def score(mask):
            return int(sum(mask[:5]))
        for m, old in [("fixed4", "mixed"), ("fixed0", "adaptive"), ("fixed8", "frozen")]:
            trace = q.trajectory(201, m, None, score)
            for a, b in zip(trace, xor.trajectory(201, old, score), strict=True):
                for k in ("masks", "correct", "best_correct", "best_mask"):
                    self.assertEqual(a[k], b[k])
                self.assertNotIn("gains", a)

    def test_off_path_scores_affect_training_only(self):
        def fork(change):
            scores = [100]*8 + [100]*16*9
            # Index 16 is guided slot 0, excluded when the initial rule uses q=4.
            scores[16] = change
            it = iter(scores)
            rows = list(q.trajectory(100, "learned", None, lambda _: next(it), develop=True))
            self.assertIsNone(next(it, None))
            return rows

        a, b = fork(100), fork(512)
        self.assertEqual(b[1]["gains"], [0, 412, 0])
        self.assertEqual(a[1]["best_correct"], b[1]["best_correct"])
        self.assertEqual(a[2:], b[2:])
        self.assertEqual(q.fit([q.example(a[1])])["constant"], 4)
        self.assertEqual(q.fit([q.example(b[1])])["constant"], 0)

    def test_transfer_threshold_intervention(self):
        policy = q.check_learn(q.ROOT / "results_quota")
        self.assertEqual((policy["field"], policy["threshold"]), ("best", 365))

        def second(count):
            it = iter([count] + [200]*79)
            return list(q.trajectory(200, "learned", policy, lambda _: next(it)))

        a, b = second(365), second(366)
        self.assertEqual(a[0]["after"], b[0]["after"])
        self.assertEqual((a[1]["quota"], b[1]["quota"]), (8, 0))
        self.assertNotEqual(a[1]["masks"], b[1]["masks"])
        self.assertTrue(all(r["quota"] == 0 for r in b[1:]))

    def test_equal_budget_and_no_test_queries(self):
        for dev, expected in ((True, 152), (False, 320)):
            with patch("quota.data", wraps=q.data) as data, \
                    patch("quota.BinaryMLP.fit", return_value=None) as fit, \
                    patch("quota.predict", return_value=np.zeros(q.SIZES["val"])):
                logs = q.run_task((100 if dev else 200, "vote", None, dev))
                self.assertEqual([c.args[2] for c in data.call_args_list], ["train", "val"])
                self.assertEqual(fit.call_count, expected)
                for trace in logs.values():
                    self.assertIsNone(trace[0]["state"])
                    self.assertEqual(trace[0]["before"], [0.25]*64)
                    self.assertEqual(len(trace), 10)

    def test_policy_change_detected_before_test(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            for name in ("development.json", "development.jsonl"):
                shutil.copyfile(q.ROOT / "results_quota" / name, dest / name)
            q.dump(dest / "policies.json", [])
            with patch("quota.data") as data:
                with self.assertRaisesRegex(ValueError, "policy changed"):
                    q.evaluate(dest)
                data.assert_not_called()

    def test_published_traces_and_checkpoints(self):
        folder = q.ROOT / "results_quota"
        self.assertEqual(len(verify(folder)), 400)
        sources, new = checkpoints.plan(folder)
        self.assertEqual(sources, ["fixed4", "batch1", "batch2", "batch2", "learned"])
        self.assertEqual(len(new), 2)
        checkpoints.audit(folder)
        counts, n = read_counts(folder / "rounds.csv")
        self.assertEqual(n, 50)
        self.assertEqual([counts[t, 2][8] for t in q.TASKS], [35, 12])


if __name__ == "__main__":
    unittest.main()
