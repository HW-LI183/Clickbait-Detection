"""Focused guards for the exploratory validation sensitivity evaluator."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import evaluate_report_sensitivities as sensitivity


class ReportSensitivityTests(unittest.TestCase):
    def test_output_is_not_replaced(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "existing.json"
            path.write_text('{"keep": true}', encoding="utf-8")
            with self.assertRaises(FileExistsError):
                sensitivity.run(path)
            self.assertEqual(json.loads(path.read_text()), {"keep": True})

    def test_cap_grid_keeps_primary_reference(self):
        self.assertEqual(sensitivity.CAPS, (200, 500, 1000, 1500))
        self.assertEqual(len(sensitivity.RELATIONS), 4)
        self.assertTrue(all(name.startswith("post_body_") for name in sensitivity.RELATIONS))

    def test_relation_matrix_preserves_id_and_column_order(self):
        rows = [
            {"id": "b", **dict(zip(sensitivity.RELATIONS, (4, 3, 2, 1)))},
            {"id": "a", **dict(zip(sensitivity.RELATIONS, (8, 7, 6, 5)))},
        ]
        with patch.object(sensitivity, "extract_batch", return_value=(rows, {})):
            result = sensitivity.relation_matrix({}, ["b", "a"], object())
        np.testing.assert_array_equal(result, [[4, 3, 2, 1], [8, 7, 6, 5]])

    def test_body_cap_and_primary_reconstruction(self):
        records = {"a": {"body_full": "one two three", "body_1000": "one two three"}}
        self.assertEqual(sensitivity.capped_bodies(records, ["a"], 2), ["one two"])
        self.assertEqual(sensitivity.capped_bodies(records, ["a"], 1000), ["one two three"])
        records["a"]["body_1000"] = "changed"
        with self.assertRaises(ValueError):
            sensitivity.capped_bodies(records, ["a"], 1000)
        with self.assertRaises(ValueError):
            sensitivity.capped_bodies(records, ["a"], 0)

    def test_numeric_scaling_fits_training_only(self):
        train = np.array([[0, 0, 0, 0], [2, 2, 2, 2]])
        held = np.array([[100, 100, 100, 100]])
        scaled_train, scaled_held = sensitivity.scaled_relations(train, held)
        np.testing.assert_allclose(scaled_train, [[-0.5] * 4, [0.5] * 4])
        np.testing.assert_allclose(scaled_held, [[49.5] * 4])

    def test_reference_guard_is_absolute_and_rejects_nan(self):
        sensitivity.verify_reference(0.7, 0.7)
        with self.assertRaises(ValueError):
            sensitivity.verify_reference(0.700001, 0.7)
        with self.assertRaises(ValueError):
            sensitivity.verify_reference(float("nan"), 0.7)


if __name__ == "__main__":
    unittest.main()
