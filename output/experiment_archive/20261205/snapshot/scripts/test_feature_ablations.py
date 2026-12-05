"""Leakage, fairness, and publication guards for nested feature ablations."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import evaluate_feature_ablations as ablation


class FeatureAblationTests(unittest.TestCase):
    def test_group_folds_are_disjoint_and_cover_every_row(self):
        labels = np.array([False, True] * 12)
        groups = np.array([f"g{i // 2}" for i in range(24)])
        seen = []
        for fit, held in ablation.grouped_folds(labels, groups, 4, ablation.SEED):
            self.assertFalse(set(groups[fit]) & set(groups[held]))
            seen.extend(held)
        self.assertEqual(sorted(seen), list(range(24)))

    def test_scaler_and_block_weight_use_training_only(self):
        fit = np.array([[0] * 15, [2] * 15])
        held = np.array([[100] * 15])
        train, validation = ablation.numeric_block(fit, held, (11, 12, 13, 14))
        np.testing.assert_allclose(train.toarray(), [[-0.5] * 4, [0.5] * 4])
        np.testing.assert_allclose(validation.toarray(), [[49.5] * 4])

    def test_feature_groups_match_documented_names(self):
        columns = ablation.VARIANTS["C_relations"][1]
        self.assertEqual(
            [ablation.FEATURE_NAMES[i] for i in columns],
            ["post_body_tfidf_cosine", "post_body_overlap_recall",
             "post_body_jaccard", "post_body_length_ratio"],
        )
        self.assertEqual(ablation.VARIANTS["C_writing"][1], tuple(range(7)))
        self.assertEqual(len(ablation.VARIANTS), 12)

    def test_setting_selection_uses_equal_complete_grid_and_stable_ties(self):
        grid = {(c, threshold): [0.7] * 3
                for c in ablation.C_VALUES for threshold in ablation.THRESHOLDS}
        choice = ablation.choose_setting(grid)
        self.assertEqual((choice["C"], choice["threshold"]), (0.1, 0.0))
        grid[10.0, -0.5] = [0.8] * 3
        self.assertEqual(ablation.choose_setting(grid)["threshold"], -0.5)
        grid[0.1, 0.0] = [0.7]
        with self.assertRaises(ValueError):
            ablation.choose_setting(grid)

    def test_all_encoders_fit_only_supplied_fitting_ids(self):
        fit_ids, held_ids = ["f0", "f1", "f2", "f3"], ["h0", "h1"]
        records = {
            key: {
                "post_text": "why you news report " + key,
                "title": "news report headline " + key,
                "body_1000": "news report body words " * 5 + key,
            }
            for key in fit_ids + held_ids
        }
        settings = {"limits": [30, 30, 50], "ngram": [1, 2], "weights": [1, 1, 1]}
        for key in held_ids:
            records[key]["post_text"] += " zzzzz"
        original = ablation.fit_relation_vectorizer
        original_char = ablation.TfidfVectorizer
        char_encoders = []

        def capture_char(**kwargs):
            encoder = original_char(**kwargs)
            char_encoders.append(encoder)
            return encoder

        with patch.object(ablation, "fit_relation_vectorizer", wraps=original) as spy, \
                patch.object(ablation, "TfidfVectorizer", side_effect=capture_char):
            matrices = ablation.build_matrices(records, fit_ids, held_ids, settings)
        self.assertEqual(spy.call_args.args[1], fit_ids)
        self.assertNotIn("zzz", char_encoders[0].vocabulary_)
        self.assertEqual(matrices["C_relations"][0].shape[1], matrices["C"][0].shape[1] + 4)
        increments = [
            matrices[f"{condition}_char"][0].shape[1] - matrices[condition][0].shape[1]
            for condition in "ABC"
        ]
        self.assertEqual(len(set(increments)), 1)
        self.assertEqual(matrices["C"][1].shape[0], len(held_ids))

    def test_existing_output_stops_before_reading_inputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            (output / "summary.json").write_text("keep", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                ablation.run(Path("missing"), output / "cache", output)
            self.assertEqual((output / "summary.json").read_text(), "keep")

    def test_exclusive_json_does_not_replace_results(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "result.json"
            ablation.exclusive_json(path, {"original": True})
            with self.assertRaises(FileExistsError):
                ablation.exclusive_json(path, {"original": False})

    def test_summary_uses_matching_baseline_and_mean_fold_ap(self):
        folds = []
        for fold in range(4):
            cells = {}
            for variant, (condition, _, _) in ablation.VARIANTS.items():
                base = {"A": 0.5, "B": 0.6, "C": 0.7}[condition]
                value = base + (0.01 if variant.endswith("_char") else 0)
                for model in ablation.MODELS:
                    cells[f"{variant}/{model}"] = {
                        **{metric: value for metric in ablation.METRICS},
                        "selected": {"C": 1, "threshold": 0},
                    }
            folds.append({"cells": cells})
        result = ablation.summarize(folds)["A_char/logistic_regression"]
        self.assertEqual(result["reference"], "A")
        self.assertAlmostEqual(result["metrics"]["average_precision"]["mean_delta"], 0.01)
        self.assertEqual(result["metrics"]["macro_f1"]["positive_folds"], 4)


if __name__ == "__main__":
    unittest.main()
