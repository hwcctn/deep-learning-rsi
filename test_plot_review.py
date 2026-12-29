"""Check the plotted examples against the recorded validation histories."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree as ET

from plot_review import draw, read_histories


class ReviewPlotTests(unittest.TestCase):
    def test_recorded_examples(self):
        data = Path(__file__).resolve().parent / "results_review" / "rounds.csv"
        series = read_histories(data)
        self.assertEqual(series[502, "repair64"], [360]*10)
        self.assertEqual(series[502, "both64"], [360, 365] + [398]*8)
        self.assertEqual(series[516, "repair64"], [337] + [349]*3 + [432]*6)
        self.assertEqual(series[516, "both64"], [337, 351, 355, 360, 371, 371, 371, 375, 381, 381])
        tree = ET.fromstring(draw(series))
        labels = [node.text for node in tree.findall(".//{*}text")]
        for text in ("种子 502", "种子 516", "仅改标签", "改标签并调阈值"):
            self.assertIn(text, labels)
        self.assertEqual(labels.count("440"), 2)
        self.assertEqual(labels.count("320"), 2)
        self.assertEqual(len(tree.findall(".//{*}circle")), 21)
        self.assertEqual(len(tree.findall(".//{*}rect")), 22)  # Includes white background.

    def test_trajectory_validation(self):
        rows = [[s, "vote", 20, m, t, 340+t] for s in (502, 516)
                for m in ("repair64", "both64") for t in range(1, 11)]
        with TemporaryDirectory() as work:
            path = Path(work)/"rounds.csv"

            def check(data):
                with path.open("w", encoding="utf-8", newline="") as f:
                    table = csv.writer(f)
                    table.writerow(["seed", "task", "flip_pct", "method", "round", "best_correct"])
                    table.writerows(data)
                return read_histories(path)

            self.assertEqual(check(rows), check(reversed(rows)))
            for message, data in (("Missing", rows[1:]), ("Duplicate", rows + rows[:1]),
                                  ("Invalid", [rows[0][:-1]+[513]] + rows[1:]),
                                  ("Decreasing", [rows[0][:-1]+[350]] + rows[1:]),
                                  ("Unpaired", [rows[0][:-1]+[339]] + rows[1:])):
                with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                    check(data)


if __name__ == "__main__":
    unittest.main()
