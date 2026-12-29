"""The prediction archive must support replay without model fitting."""
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from audit_review import verify, decode
from review import q, FILES, np, pack


class ReviewReplayTests(unittest.TestCase):
    def setUp(self):
        self.folder = q.ROOT/"results_review"

    def test_decode_bit_order(self):
        bits = np.array([1, 0, 1, 1, 0, 0, 0, 0] * 64)
        self.assertEqual(pack(bits), "b0"*64)
        item = dict(seed=500, task="vote", predictions=[[[2], pack(bits)]])
        np.testing.assert_equal(decode(item, 500, "vote")[2,], bits)
        item["predictions"] *= 2
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            decode(item, 500, "vote")

    def test_offline_replay(self):
        with patch.object(q.BinaryMLP, "fit", side_effect=AssertionError("Unexpected training")):
            rows = verify(self.folder)
        self.assertEqual(len(rows), 1536)

    def test_altered_prediction_with_recomputed_manifest(self):
        # A one-bit prediction edit must change the recomputed score by one.
        with TemporaryDirectory() as scratch:
            dst = Path(scratch)
            for name in (*FILES, "summary.csv"):
                shutil.copyfile(self.folder/name, dst/name)
            path = dst/"predictions.jsonl"
            lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
            item = json.loads(lines[0])
            pred = item["predictions"][0]
            pred[1] = f"{int(pred[1][0], 16)^8:x}" + pred[1][1:]
            lines[0] = q.log_line(item)
            path.write_text("".join(lines), encoding="utf-8", newline="\n")
            info = q.load(self.folder, "manifest.json")
            info["sha256"] = q.hashes(dst, FILES)
            q.dump(dst/"manifest.json", info)
            q.dump(dst/"evaluation.json", q.hashes(dst, ("manifest.json", "summary.csv")))
            with self.assertRaisesRegex(ValueError, "Replay mismatch"):
                verify(dst)


if __name__ == "__main__":
    unittest.main()
