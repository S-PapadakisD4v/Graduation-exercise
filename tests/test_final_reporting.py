"""Integrity checks against a saved full run; no model loading or generation."""
import copy
import json
import unittest
from pathlib import Path

from src.final_reporting import read_csv, validate


class FinalResultIntegrityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        runs = sorted((root / "results/raw").glob("*/rag/summary.csv"))
        if not runs:
            raise unittest.SkipTest("Run the final experiments first to verify saved result integrity.")
        cls.run_dir = runs[-1].parents[1]
        cls.original = [
            json.loads((cls.run_dir / "setup.json").read_text(encoding="utf-8")),
            read_csv(cls.run_dir / "retrieval/summary.csv"),
            read_csv(cls.run_dir / "rag/summary.csv"),
            read_csv(cls.run_dir / "retrieval/per_query.csv"),
            read_csv(cls.run_dir / "rag/per_question.csv"),
            read_csv(cls.run_dir / "retrieval/rankings.csv"),
        ]

    def setUp(self):
        self.data = copy.deepcopy(self.original)

    def check(self):
        return validate(self.run_dir, *self.data)

    def test_complete_saved_run(self):
        result = self.check()
        self.assertEqual(result["retrieval_rows"], 216)
        self.assertEqual(result["rag_rows"], 72)

    def test_missing_row_rejected(self):
        self.data[3].pop()
        with self.assertRaisesRegex(ValueError, "Missing, duplicate"):
            self.check()

    def test_wrong_average_rejected(self):
        self.data[1][0]["mrr"] = "0.1"
        with self.assertRaisesRegex(ValueError, "mrr"):
            self.check()

    def test_reference_mismatch_rejected(self):
        self.data[4][0]["reference_answer"] = "A reference for a different question."
        with self.assertRaisesRegex(ValueError, "reference mismatch"):
            self.check()

    def test_reversed_score_direction_rejected(self):
        self.data[5][0]["score_direction"] = "lower_is_better"
        with self.assertRaisesRegex(ValueError, "direction label"):
            self.check()

    def test_reversed_distance_scores_rejected(self):
        row = next(r for r in self.data[5] if r["metric"] == "euclidean")
        row["score"] = "1000"
        with self.assertRaisesRegex(ValueError, "wrong order"):
            self.check()


if __name__ == "__main__":
    unittest.main()
