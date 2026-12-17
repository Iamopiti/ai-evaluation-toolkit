import unittest

from ai_eval_toolkit.dataset_qa import check_dataset
from ai_eval_toolkit.rubric import evaluate


class RubricTests(unittest.TestCase):
    def setUp(self):
        self.rubric = [
            {"name": "Accuracy", "weight": 3},
            {"name": "Tone", "weight": 1},
        ]

    def test_weighted_score_and_grade(self):
        result = evaluate(self.rubric, {"Accuracy": 5, "Tone": 1})
        self.assertAlmostEqual(result.weighted_score, 4.0)
        self.assertAlmostEqual(result.percentage, 80.0)
        self.assertEqual(result.grade, "B")
        self.assertEqual(result.weakest().name, "Tone")

    def test_missing_score_rejected(self):
        with self.assertRaises(ValueError):
            evaluate(self.rubric, {"Accuracy": 4})

    def test_out_of_range_score_rejected(self):
        with self.assertRaises(ValueError):
            evaluate(self.rubric, {"Accuracy": 6, "Tone": 3})

    def test_duplicate_criterion_rejected(self):
        with self.assertRaises(ValueError):
            evaluate(
                [{"name": "Accuracy", "weight": 1}, {"name": "Accuracy", "weight": 2}],
                {"Accuracy": 4},
            )


class DatasetQATests(unittest.TestCase):
    def test_clean_dataset_passes(self):
        rows = [
            {"text": "Good service", "label": "positive"},
            {"text": "Bad service", "label": "negative"},
        ]
        report = check_dataset(rows, allowed_labels={"positive", "negative"})
        self.assertTrue(report.ok)
        self.assertEqual(report.total_rows, 2)

    def test_problems_are_reported(self):
        rows = [
            {"text": "Good service", "label": "positive"},
            {"text": "good  service", "label": "positive"},   # duplicate (normalised)
            {"text": "", "label": "negative"},                # empty text
            {"text": "Meh", "label": ""},                     # missing label
            {"text": "Odd one", "label": "mixed"},            # invalid label
        ]
        report = check_dataset(rows, allowed_labels={"positive", "negative"})
        self.assertFalse(report.ok)
        self.assertEqual(len(report.problems), 4)

    def test_imbalance_ratio(self):
        rows = [{"text": f"item {i}", "label": "positive"} for i in range(9)]
        rows.append({"text": "item x", "label": "negative"})
        report = check_dataset(rows)
        self.assertAlmostEqual(report.imbalance_ratio, 9.0)


if __name__ == "__main__":
    unittest.main()
