"""Tests for descriptive human-review counts and training-only selection."""

import tempfile
import unittest
from pathlib import Path

import analyze_error_reviews as review
import validate_selected_features as validation


class ReviewFollowupTests(unittest.TestCase):
    def test_category_counts_keep_uncertain_separate(self):
        a = {"a": {"flag": "1"}, "b": {"flag": "uncertain"}, "c": {"flag": "0"}}
        b = {"a": {"flag": "1"}, "b": {"flag": "0"}, "c": {"flag": "1"}}
        result = review.category_counts(a, b, list(a), "flag")
        self.assertEqual(result["both_positive"], 1)
        self.assertEqual(result["reviewer_a_uncertain"], 1)
        self.assertEqual(result["reviewer_b_positive"], 2)
        self.assertEqual(result["disagreements"], 2)

    def test_original_label_comparison_has_determinate_denominators(self):
        a = {key: {"proposed_label": value} for key, value in
             (("a", "clickbait"), ("b", "uncertain"), ("c", "no-clickbait"))}
        b = {key: {"proposed_label": value} for key, value in
             (("a", "clickbait"), ("b", "no-clickbait"), ("c", "clickbait"))}
        key = {row_id: {"truth_class": "no-clickbait"} for row_id in a}
        result = review.label_counts(a, b, key)
        self.assertEqual(result["joint_determinate"], 1)
        self.assertEqual(result["joint_determinate_disagrees_original"], 1)
        self.assertEqual(result["reviewer_a"]["determinate"], 2)
        self.assertEqual(result["reviewer_a"]["matches_original"], 1)
        self.assertEqual(result["reviewer_label_disagreements"], 2)

    def test_review_output_guard_precedes_input_loading(self):
        with tempfile.TemporaryDirectory() as temporary:
            existing = Path(temporary)
            with self.assertRaises(FileExistsError):
                review.run(Path("missing"), existing, existing / "new.csv")

    def test_four_fold_grid_has_stable_ties(self):
        grid = {(c, t): [0.7] * 4 for c in validation.C_VALUES for t in validation.THRESHOLDS}
        chosen = validation.choose_setting(grid)
        self.assertEqual((chosen["C"], chosen["threshold"]), (0.1, 0))
        grid[10, -0.5] = [0.8] * 4
        self.assertEqual(validation.choose_setting(grid)["C"], 10)
        grid[0.1, 0] = [0.7] * 3
        with self.assertRaises(ValueError):
            validation.choose_setting(grid)

    def test_validation_ids_exclude_test_and_reject_crossing_groups(self):
        rows = {
            "train": {"split": "train", "group_id": "g0"},
            "val": {"split": "validation", "group_id": "g1"},
            "test": {"split": "test", "group_id": "g2"},
        }
        self.assertEqual(validation.validation_ids(rows, ["train"]), ["val"])
        rows["val"]["group_id"] = "g0"
        with self.assertRaises(ValueError):
            validation.validation_ids(rows, ["train"])

    def test_validation_output_guard_precedes_input_loading(self):
        with tempfile.TemporaryDirectory() as temporary:
            existing = Path(temporary)
            with self.assertRaises(FileExistsError):
                validation.run(Path("missing"), existing, existing / "new")


if __name__ == "__main__":
    unittest.main()
