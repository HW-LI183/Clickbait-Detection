"""Tests for deterministic, disjoint, and genuinely pending review packets."""

import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from review_errors import (
    FLAGS, REVIEW_COLUMNS, load_review, select_sample, stratum, summarize,
    verify_prediction_bytes, write_csv,
)


def prediction(row_id, base_correct, current_correct, truth="clickbait"):
    other = "no-clickbait" if truth == "clickbait" else "clickbait"
    return {
        "id": row_id, "truth_class": truth,
        "models": {
            "A/logistic_regression": {
                "correct": base_correct, "prediction": truth if base_correct else other,
            },
            "C/logistic_regression": {
                "correct": current_correct, "prediction": truth if current_correct else other,
            },
        },
    }


class ErrorReviewTests(unittest.TestCase):
    def test_four_strata_are_disjoint(self):
        self.assertEqual(stratum(prediction("a", False, True)), "corrected")
        self.assertEqual(stratum(prediction("a", True, False)), "introduced")
        self.assertEqual(stratum(prediction("a", False, False)), "persistent_fn")
        self.assertEqual(stratum(prediction("a", False, False, "no-clickbait")), "persistent_fp")
        self.assertIsNone(stratum(prediction("a", True, True)))

    def test_sample_is_stable_under_input_order_and_has_no_repeats(self):
        rows = {}
        for i in range(40):
            rows[str(i)] = prediction(str(i), i % 2 == 0, i % 3 == 0)
        first = select_sample(rows, 3)
        second = select_sample(dict(reversed(list(rows.items()))), 3)
        self.assertEqual(first, second)
        self.assertEqual(len(first[0]), len(set(first[0])))

    def test_blank_packets_cannot_be_summarized(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "review.csv"
            write_csv(path, REVIEW_COLUMNS, [{"id": "a"}])
            with self.assertRaises(ValueError):
                load_review(path, {"a"})

    def test_identity_flags_and_rationale_are_required(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "review.csv"
            row = {"id": "a", "reviewer": "human", "rationale": "Specific reason",
                   "proposed_label": "uncertain", **{flag: "0" for flag in FLAGS}}
            write_csv(path, REVIEW_COLUMNS, [row])
            self.assertEqual(load_review(path, {"a"})[0], "human")
            with self.assertRaises(ValueError):
                load_review(path, {"other_id"})

    def test_independent_review_confirmation_is_required(self):
        with self.assertRaises(ValueError):
            summarize(Path("missing"), Path("a"), Path("b"), Path("out"))

    def test_model_labels_are_not_in_packet_columns(self):
        self.assertNotIn("truth_class", REVIEW_COLUMNS)
        self.assertNotIn("stratum", REVIEW_COLUMNS)
        self.assertFalse(any("prediction" in column for column in REVIEW_COLUMNS))

    def test_only_checkout_line_ending_changes_are_accepted(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "predictions.jsonl"
            canonical = b'{"id":"a"}\n'
            digest = hashlib.sha256(canonical).hexdigest()
            path.write_bytes(canonical.replace(b"\n", b"\r\n"))
            self.assertEqual(verify_prediction_bytes(path, digest)["canonical_lf_sha256"], digest)
            path.write_bytes(b'{"id":"changed"}\r\n')
            with self.assertRaises(ValueError):
                verify_prediction_bytes(path, digest)

    def test_completed_synthetic_reviews_report_agreement_and_disagreements(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            key_path = directory / "private_key.csv"
            write_csv(key_path, ("id", "stratum"), [{"id": "a", "stratum": "introduced"}])
            manifest = {"private_key_sha256": hashlib.sha256(key_path.read_bytes()).hexdigest()}
            (directory / "sample_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            for name, charged in (("synthetic_a", "0"), ("synthetic_b", "1")):
                row = {"id": "a", "reviewer": name, "proposed_label": "uncertain",
                       "rationale": "Synthetic unit test only", **{flag: "0" for flag in FLAGS}}
                row["charged_wording"] = charged
                write_csv(directory / f"{name}.csv", REVIEW_COLUMNS, [row])
            result = summarize(
                directory, directory / "synthetic_a.csv", directory / "synthetic_b.csv",
                directory / "summary.json", confirmed=True,
            )
            self.assertEqual(result["agreement"]["charged_wording"]["agreement"], 0)
            self.assertEqual(result["disagreement_cells"], 1)
            self.assertIsNone(result["agreement"]["extraction_noise"]["cohen_kappa"])
            with (directory / "disagreements.csv").open(newline="") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 1)


if __name__ == "__main__":
    unittest.main()
