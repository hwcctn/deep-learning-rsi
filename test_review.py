"""Counterfactual checks for label review, independent of saved search results."""
import unittest
from unittest.mock import patch

import review as r
from review import np, q


BASE = dict(field="best", threshold=365, left=8, right=0)


class ReviewTests(unittest.TestCase):
    def test_new_paired_seeds_and_nested_flips(self):
        previous = set(range(50)).union(q.DEV, q.HELD, r.shift.DEV, r.shift.HELD)
        self.assertFalse(previous.intersection(r.SEEDS))
        self.assertEqual(len(set(r.SEEDS)), len(r.SEEDS))
        self.assertEqual(len(r.SEEDS), 32)
        for seed in r.SEEDS:
            _, a, ids, verified = r.validation(seed, "xor")
            _, b, other, _ = r.validation(seed, "vote")
            self.assertEqual(len(set(ids)), 64)
            np.testing.assert_array_equal(ids, other)
            np.testing.assert_array_equal(verified, a[0][ids])
            last = np.zeros(512, dtype=bool)
            for f in (0, 10, 20, 30):
                changed = a[f] != a[0]
                np.testing.assert_array_equal(changed, b[f] != b[0])
                self.assertTrue(np.all(changed[last]))
                last = changed

    def test_only_reference_receives_noise_rate(self):
        labels = np.zeros(512, dtype=int)
        ids, y = np.arange(64), np.ones(64, dtype=int)
        for method, budget in r.BUDGET.items():
            with patch.object(r, "prepare", wraps=r.prepare) as prepare:
                r.settings(BASE, method, 30, labels, ids, y)
                args, kwargs = prepare.call_args
                self.assertEqual(kwargs, {"known_pct": 30} if method == "known" else {})
                np.testing.assert_array_equal(args[3], ids[:budget])
                np.testing.assert_array_equal(args[4], y[:budget])
            if method != "known":
                with self.assertRaises(ValueError):
                    r.prepare(BASE, method, labels, ids[:budget], y[:budget], known_pct=30)
        with self.assertRaises(ValueError):
            r.prepare(BASE, "known", labels, ids[:0], y[:0])

    def test_rejects_oversized_or_invalid_review(self):
        for ids in (np.arange(64), np.zeros(16, dtype=int), np.arange(-1, 15),
                    np.arange(497, 513)):
            with self.assertRaises(ValueError):
                r.prepare(BASE, "adjust16", np.zeros(512), ids, np.ones(len(ids)))

    def test_all_error_counts_and_cutoff_ties(self):
        for method in ("adjust16", "adjust64", "both64"):
            m = r.BUDGET[method]
            ids = np.arange(m)
            for k in range(m+1):
                # Integer arithmetic tests flooring and capping before the residual correction.
                num = min(k, m//2) * (448 if method == "both64" else 512)
                den = m*512
                expected = (365*den - 218*num) // den
                rule, _, wrong, _ = r.prepare(BASE, method, np.zeros(512, dtype=int),
                                               ids, (ids < k).astype(int))
                self.assertEqual(wrong, k)
                self.assertEqual(rule["threshold"], expected)
                self.assertEqual(q.decide(rule, {"best": expected}), 8)
                self.assertEqual(q.decide(rule, {"best": expected + 1}), 0)
        for f, expected in ((0, 365), (10, 343), (20, 321), (30, 299)):
            rule, *_ = r.prepare(BASE, "known", np.zeros(512), [], [], known_pct=f)
            self.assertEqual(rule["threshold"], expected)

    def test_repairs_are_local_and_controlled(self):
        noisy = np.ones(512, dtype=int)
        ids, clean = r.sample_ids(500), np.ones(64, dtype=int)
        clean[16:32] = 0  # No disagreement visible to the smaller review.
        for method, limit, changed in (("raw", 365, 0), ("adjust16", 365, 0),
                                       ("adjust64", 310, 0), ("repair64", 365, 16),
                                       ("both64", 317, 16)):
            rule, scored, _, repairs = r.settings(BASE, method, 10, noisy, ids, clean)
            self.assertEqual((rule["threshold"], repairs), (limit, changed))
            expected = np.ones(512, dtype=int)
            expected[ids[16:16+changed]] = 0
            np.testing.assert_array_equal(scored, expected)
            self.assertTrue(np.all(noisy == 1))
            self.assertEqual(BASE["threshold"], 365)

    def test_same_feedback_can_change_next_decision(self):
        ids, clean = np.arange(64), np.ones(64, dtype=int)
        clean[:16] = 0
        args = (20, np.ones(512, dtype=int), ids, clean)
        a, labels_a, *_ = r.settings(BASE, "repair64", *args)
        b, labels_b, *_ = r.settings(BASE, "both64", *args)
        np.testing.assert_array_equal(labels_a, labels_b)
        # The same top score of 318 crosses the residual threshold 317 only.
        def trace(rule):
            scores = iter([318, 317] + [260]*78)
            return list(q.trajectory(500, "learned", rule, lambda mask: next(scores)))
        x, y = trace(a), trace(b)
        self.assertEqual(x[0], y[0])
        self.assertEqual(x[1]["before"], y[1]["before"])
        self.assertEqual((x[1]["quota"], y[1]["quota"]), (8, 0))
        self.assertNotEqual(x[1]["masks"], y[1]["masks"])
        self.assertEqual([t["quota"] for t in y[1:]], [0]*9)

    def test_search_is_paired_and_test_blind(self):
        with patch.object(q, "data", wraps=q.data) as data, \
                patch.object(q.BinaryMLP, "fit", return_value=None) as fit, \
                patch.object(q, "predict", side_effect=lambda _, x, m: x[:, m[0]] > 0):
            traces, _, _, predictions, cost = r.run_task((500, "vote", BASE))
        self.assertEqual([call.args[2] for call in data.call_args_list], ["train", "val"])
        self.assertEqual(len(traces), 4*6)
        self.assertEqual(cost[2], 4*6*10*8)
        self.assertEqual(cost[2], cost[3]+cost[4])
        self.assertEqual(cost[3], fit.call_count)
        self.assertEqual(len(predictions["predictions"]), fit.call_count)
        clean = []
        for trace in traces:
            self.assertEqual(len(trace), 10)
            self.assertEqual(trace[0]["masks"], traces[0][0]["masks"])
            if trace[0]["flip_pct"] == 0:
                clean.append([{k: v for k, v in row.items() if k != "method"} for row in trace])
        self.assertEqual(len(clean), 6)
        for other in clean[1:]:
            self.assertEqual(clean[0], other)


if __name__ == "__main__":
    unittest.main()
