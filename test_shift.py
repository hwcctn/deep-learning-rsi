"""Checks of the capacity, controls and integrity of the shifted-feedback loop."""
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import unittest
from unittest.mock import patch

import shift as x
from shift import q
from quota_policy import decide
from audit_shift import verify
from plot_shift import paired_gains
import reproduce


class ShiftTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rule = x.base_rule()
        cls.folder = q.ROOT / "results_shift"

    def test_rate_equivalence_on_all_counts(self):
        for n in x.SIZES:
            scaled = x.scaled(self.rule, n)
            for count in range(n+1):
                expected = 8 if count*512 <= 365*n else 0
                self.assertEqual(decide(scaled, dict(best=count)), expected)
        self.assertEqual(self.rule["threshold"], 365)
        self.assertEqual(x.scaled(self.rule, 512), self.rule)

    def test_change_only_sample_count(self):
        # At the same 75% score all rate policies choose weighted sampling.
        for n, raw in ((128, 8), (512, 0), (1024, 0)):
            state = dict(best=n*3//4)
            self.assertEqual(decide(self.rule, state), raw)
            self.assertEqual(decide(x.scaled(self.rule, n), state), 0)
        self.assertEqual(decide(self.rule, dict(best=512)), 0)
        self.assertEqual(decide(x.scaled(self.rule, 1024), dict(best=512)), 8)

    def test_disjoint_development_and_unseen_seeds(self):
        self.assertFalse(set(x.DEV) & set(x.HELD))
        earlier = set(q.DEV) | set(q.HELD) | set(range(50))
        self.assertFalse(earlier & (set(x.DEV) | set(x.HELD)))
        self.assertEqual(len(set(x.DEV)), len(x.DEV))
        self.assertEqual(len(set(x.HELD)), len(x.HELD))

    def test_no_test_data_or_extra_evaluation_queries(self):
        for dev, per_condition in ((True, 152), (False, 320)):
            rules = x.start(self.rule)
            with patch("quota.data", wraps=q.data) as data, \
                    patch("quota.BinaryMLP.fit", return_value=None), \
                    patch("quota.predict", return_value=x.np.zeros(1024, dtype=int)):
                traces, cost = x.run_task((300 if dev else 400, "vote", self.rule, rules, dev))
                self.assertEqual([c.args[2] for c in data.call_args_list], ["train"])
                self.assertEqual(cost[2], per_condition * len(x.CONDITIONS))
                self.assertEqual(cost[3]+cost[4], cost[2])
                for trace in traces:
                    self.assertEqual(trace[0]["masks"], traces[0][0]["masks"])
                    self.assertEqual(len(trace), 10)
                    self.assertEqual("gains" in trace[1], dev)

    def test_intervention_before_selection(self):
        # At n=128, changing only the best count from 91 to 92 leaves the
        # ranking and weight update intact, but changes the next quota.
        def start(count):
            scores = iter([count] + [50]*79)
            return list(x.trajectory(400, "rate", x.scaled(self.rule, 128),
                                     lambda _: next(scores), False))
        a, b = start(91), start(92)
        self.assertEqual(a[0]["after"], b[0]["after"])
        self.assertEqual((a[1]["quota"], b[1]["quota"]), (8, 0))
        self.assertNotEqual(a[1]["masks"], b[1]["masks"])

    def test_corrupted_rules_fail_closed(self):
        with TemporaryDirectory() as work:
            dst = Path(work)
            for name in (*x.LEARN_FILES, "development.json"):
                shutil.copyfile(self.folder/name, dst/name)
            q.dump(dst/"policies.json", {})
            with self.assertRaisesRegex(ValueError, "Development data"):
                x.check_search(dst)

    def test_recorded_feedback_and_plot(self):
        rows = verify(self.folder)
        gains = paired_gains(self.folder/"summary.csv")
        self.assertEqual(len(rows), 1536)
        for flip in x.FLIPS:
            self.assertEqual(gains[flip, 512, "raw"], gains[flip, 512, "rate"])
            for n in x.SIZES:
                sums = {m: sum(int(r["test_correct"]) for r in rows
                               if (r["method"], int(r["n_val"]), int(r["flip_pct"])) == (m, n, flip))
                        for m in x.METHODS}
                for m in ("rate", "refit", "raw"):
                    expected = (sums[m]-sums["fixed4"])*100 / (len(x.HELD)*2*2048)
                    self.assertAlmostEqual(expected, gains[flip, n, m])

    def test_replay_does_not_start_training(self):
        with patch("reproduce.call") as run:
            reproduce.reproduce()
            self.assertEqual([request.args for request in run.call_args_list], [
                ("audit.py", "results"),
                ("audit_prior.py", "results_prior", "--baseline", "results"),
                ("audit_xor.py", "results_xor"),
                ("audit_quota.py", "results_quota"),
                ("checkpoints.py", "results_quota", "--audit"),
                ("audit_shift.py", "results_shift"),
                ("audit_review.py", "results_review"),
            ])

    def test_refit_rejects_existing_folders(self):
        with TemporaryDirectory() as work, patch("reproduce.call") as run:
            with self.assertRaises(FileExistsError):
                reproduce.reproduce("shift", work, 2)
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
