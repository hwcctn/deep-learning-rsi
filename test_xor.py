"""Check feedback, paired exploration, stage separation and replay on XOR."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import xor
from audit_xor import verify
from plot_xor import rates
import numpy as np


class InteractionTests(unittest.TestCase):
    def test_data_streams(self):
        for seed in (0, 4, 13):
            i, j = xor.signal(seed)
            self.assertNotEqual(i, j)
            samples = []
            for part, n in xor.SIZES.items():
                x, y = xor.dataset(seed, part)
                self.assertEqual(x.shape, (n, xor.D))
                np.testing.assert_array_equal(y, x[:, i] != x[:, j])
                samples.append(x[:100])
            for k, sub in enumerate(samples):
                for previous in samples[:k]:
                    self.assertFalse(np.array_equal(sub, previous))

    def test_budget_and_paired_draws(self):
        scores = lambda mask: int(mask[0])
        logs = {m: list(xor.trajectory(9, m, scores)) for m in xor.MODES}
        for records in logs.values():
            self.assertEqual(len(records), xor.ROUNDS)
            self.assertEqual(records[0]["masks"], logs["frozen"][0]["masks"])
            for r in records:
                self.assertEqual(len(r["masks"]), xor.POPULATION)
                for mask in r["masks"]:
                    self.assertEqual(len(set(mask)), xor.K)
        for a, b in zip(logs["frozen"], logs["mixed"], strict=True):
            self.assertEqual(a["masks"][:4], b["masks"][:4])
        self.assertNotEqual(logs["mixed"][1]["masks"][4:], logs["frozen"][1]["masks"][4:])

    def test_first_hit_and_ties(self):
        for mode in xor.MODES:
            log = list(xor.trajectory(2, mode, lambda mask: 100))
            self.assertEqual(log[-1]["best_mask"], log[0]["masks"][0])
        records = [{"masks": [[1, 3]]}, {"masks": [[1, 2], [2, 1]]}]
        self.assertEqual(xor.stats(records, [1, 2]), (2, 2))
        self.assertEqual(xor.stats(records, [2, 3]), ("", 0))

    def test_test_data_not_requested_during_search(self):
        with patch("xor.dataset", wraps=xor.dataset) as data, \
                patch("xor.BinaryMLP.fit", return_value=None), \
                patch("xor.predict", return_value=np.zeros(xor.SIZES["val"])):
            xor.search_seed(7)
            self.assertEqual([c.args[1] for c in data.call_args_list], ["train", "val"])

    def test_replay_and_plot(self):
        folder = xor.ROOT / "results_xor"
        seeds, logs, _, _ = verify(folder)
        left, right = rates(folder / "rounds.csv")
        for i, mode in enumerate(xor.MODES):
            rows = [logs[s, mode] for s in seeds]
            total = sum(xor.hits(r[-1], xor.signal(s)) for s, r in zip(seeds, rows))
            found = sum(bool(xor.stats(r, xor.signal(s))[0]) for s, r in zip(seeds, rows))
            self.assertAlmostEqual(left[i][-1], 100 * found / len(seeds))
            self.assertAlmostEqual(right[i][-1], 100 * total / (len(seeds)*xor.POPULATION))

    def test_seed13_intervention(self):
        # Alter only one score in memory. Neither the fit nor the published log is changed.
        trace = xor.read_traces(xor.ROOT / "results_xor")[13, "mixed"]
        self.assertEqual(trace[6]["correct"][7], 512)

        def replay(count):
            scores = [n for r in trace[:7] for n in r["correct"]]
            scores[6 * xor.POPULATION + 7] = count
            stream = iter(scores)
            # Dummy zeros on round 8. Only its proposals are used in the comparison.
            seen = []

            def score(mask):
                seen.append(mask.tolist())
                return next(stream, 0)

            run = xor.trajectory(13, "mixed", score)
            for _ in range(7):
                seventh = next(run)
            next(run)
            return seventh, seen[-xor.POPULATION:]

        real, original = replay(512)
        changed, altered = replay(250)
        self.assertEqual(original, trace[7]["masks"])
        self.assertEqual(original[:4], altered[:4])
        self.assertEqual(real["after"][28], 0.26)
        self.assertEqual(changed["after"][28], 0.02)
        self.assertEqual(xor.hits({"masks": original}, [28, 47]), 1)
        self.assertEqual(xor.hits({"masks": altered}, [28, 47]), 0)

    def test_corruption_rejected_before_evaluation(self):
        with TemporaryDirectory() as work:
            dest = Path(work) / "one"
            with patch("xor.BinaryMLP.fit", return_value=None), \
                    patch("xor.predict", return_value=np.zeros(xor.SIZES["val"])):
                xor.select(dest, [3])
            with self.assertRaises(FileExistsError):
                xor.select(dest, [3])
            (dest / "choices.json").write_text("{}", encoding="utf-8")
            with patch("xor.dataset") as data:
                with self.assertRaisesRegex(ValueError, "Search records changed"):
                    xor.evaluate(dest)
                data.assert_not_called()


if __name__ == "__main__":
    unittest.main()
