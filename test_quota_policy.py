"""Boundary cases and an independent exhaustive check of the quota learner."""
import json
import random
import unittest

from quota_policy import ACTIONS, decide, features, fit


def row(best, overlap, gains):
    return dict(best=best, overlap=overlap, gains=gains)


def exhaustive(rows):
    """Directly score every action pair at every threshold on small inputs."""
    actions = (4, 0, 8)
    totals = [sum(r["gains"][j] for r in rows) for j in range(3)]
    constant = actions[totals.index(max(totals))]
    result = dict(n=len(rows), field=None, threshold=None, left=constant,
                  right=constant, gain=max(totals), constant=constant,
                  constant_gain=max(totals))
    for field in ("best", "overlap"):
        for t in sorted({r[field] for r in rows}):
            size = sum(r[field] <= t for r in rows)
            if 10 * min(size, len(rows) - size) < len(rows):
                continue
            for i, a in enumerate(actions):
                for j, b in enumerate(actions):
                    score = sum(r["gains"][i if r[field] <= t else j] for r in rows)
                    if score > result["gain"]:
                        result.update(field=field, threshold=t, left=a, right=b,
                                      gain=score)
    return result


class QuotaPolicyTests(unittest.TestCase):
    def test_features_count_unordered_pairs(self):
        masks = [list(range(16)) for _ in range(8)]
        self.assertEqual(features(masks, 512), {"best": 512, "overlap": 28 * 16})
        masks[-1] = list(range(8, 24))
        self.assertEqual(features(masks, 291)["overlap"], 21 * 16 + 7 * 8)
        with self.assertRaises(ValueError):
            features(masks[:-1], 0)

    def test_constant_and_split_ties(self):
        self.assertEqual(ACTIONS, (4, 0, 8))
        p = fit([row(i, i, [2, 2, 2]) for i in range(5)])
        self.assertEqual(p, dict(n=5, field=None, threshold=None, left=4,
                                 right=4, gain=10, constant=4, constant_gain=10))
        self.assertEqual(decide(p, {}), 4)
        self.assertEqual(fit([row(0, 0, [0, 1, 1])])["constant"], 0)

    def test_field_threshold_and_action_ties(self):
        rows = [row(30, 3, [0, 5, 5]), row(10, 1, [5, 0, 0]), row(20, 2, [0, 0, 0])]
        p = fit(rows)
        self.assertEqual(p, dict(n=3, field="best", threshold=10, left=4,
                                 right=0, gain=10, constant=4, constant_gain=5))
        self.assertEqual(decide(p, {"best": 10}), 4)
        self.assertEqual(decide(p, {"best": 11}), 0)

    def test_overlap_and_json_roundtrip(self):
        p = fit([row(3, 6, [0, 0, 1]), row(3, 7, [1, 0, 0])])
        self.assertEqual(p["field"], "overlap")
        p = json.loads(json.dumps(p))
        self.assertEqual(decide(p, {"overlap": 6}), 8)
        self.assertEqual(decide(p, {"overlap": 7}), 4)

    def test_minimum_branch_size_and_tied_values(self):
        rows = [row(1, 0, [10, 0, 0])] + [row(2, 0, [0, 1, 0])] * 10
        self.assertEqual(fit(rows[:10])["threshold"], 1)
        self.assertIsNone(fit(rows)["field"])
        self.assertIsNone(fit(list(reversed(rows)))["field"])

    def test_reject_bad_inputs(self):
        for rows in ([], [row(0, 0, [1, 2])], [row(0, 0, [1, 2, -1])],
                     [row(0, 0, [1.5, 1, 0])], [row(-1, 0, [1, 2, 3])]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                fit(rows)

    def test_matches_exhaustive_search(self):
        rng = random.Random(132)
        for n in (1, 2, 9, 10, 11, 20, 21, 31, 144, 576):
            rows = [row(rng.randrange(5), rng.randrange(9),
                        [rng.randrange(5) for _ in ACTIONS]) for _ in range(n)]
            with self.subTest(n=n):
                self.assertEqual(fit(rows), exhaustive(rows))
                self.assertEqual(fit(rows), fit(reversed(rows)))


if __name__ == "__main__":
    unittest.main()
