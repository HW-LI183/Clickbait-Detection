"""Checks for preserving human decisions and rejecting altered review context."""

import copy
import tempfile
import unittest
from pathlib import Path

import summarize_adjudication as summary


class AdjudicationTests(unittest.TestCase):
    def setUp(self):
        self.a = {
            row_id: {**{flag: "0" for flag in summary.FLAGS},
                     "proposed_label": "clickbait", "rationale": "Original A reason"}
            for row_id in ("a", "b")
        }
        self.b = copy.deepcopy(self.a)
        self.b["a"]["extraction_noise"] = "1"
        self.b["b"]["proposed_label"] = "no-clickbait"
        self.key = {
            row_id: {"stratum": "corrected", "truth_class": "no-clickbait"}
            for row_id in self.a
        }
        self.records = {
            row_id: {"post_text": "Teaser", "title": "Title", "body_1000": "Visible body"}
            for row_id in self.a
        }
        self.adjudications = []
        for row_id, field, value in (
            ("a", "extraction_noise", "1"), ("b", "proposed_label", "uncertain"),
        ):
            self.adjudications.append({
                "id": row_id, "stratum": "corrected", "category": field,
                **self.records[row_id],
                "reviewer_a_value": self.a[row_id][field],
                "reviewer_b_value": self.b[row_id][field],
                "reviewer_a_rationale": self.a[row_id]["rationale"],
                "reviewer_b_rationale": self.b[row_id]["rationale"],
                "adjudicator": "Human", "adjudicated_value": value,
                "adjudication_rationale": "Final human reason",
            })

    def merge(self, rows=None):
        return summary.merge_decisions(
            self.a, self.b, self.key, self.records,
            self.adjudications if rows is None else rows,
        )

    def test_merge_retains_agreements_and_uncertain_without_changing_inputs(self):
        before = copy.deepcopy((self.a, self.b, self.adjudications))
        resolved, decisions = self.merge()
        self.assertEqual(resolved[0]["extraction_noise"], "1")
        self.assertEqual(resolved[0]["charged_wording"], "0")
        self.assertEqual(resolved[1]["proposed_label"], "uncertain")
        self.assertEqual(resolved[1]["label_matches_original"], "uncertain")
        self.assertEqual(len(decisions), 2)
        self.assertEqual(before, (self.a, self.b, self.adjudications))

    def test_missing_duplicate_and_unexpected_pairs_rejected(self):
        unknown = {**self.adjudications[0], "category": "charged_wording"}
        for rows in (
            self.adjudications[:1],
            self.adjudications + self.adjudications[:1],
            [unknown, self.adjudications[1]],
        ):
            with self.subTest(rows=len(rows)), self.assertRaises(ValueError):
                self.merge(rows)

    def test_source_context_and_original_rationales_cannot_change(self):
        for field in (
            "stratum", "post_text", "title", "body_1000",
            "reviewer_a_value", "reviewer_b_value",
            "reviewer_a_rationale", "reviewer_b_rationale",
        ):
            rows = copy.deepcopy(self.adjudications)
            rows[0][field] = "Changed"
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.merge(rows)

    def test_incomplete_or_invalid_decisions_rejected(self):
        for field, value in (
            ("adjudicator", " "), ("adjudication_rationale", ""),
            ("adjudicated_value", ""), ("adjudicated_value", "clickbait"),
        ):
            rows = copy.deepcopy(self.adjudications)
            rows[0][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                self.merge(rows)
        rows = copy.deepcopy(self.adjudications)
        rows[1]["adjudicated_value"] = "1"
        with self.assertRaises(ValueError):
            self.merge(rows)

    def test_surrounding_decision_whitespace_is_trimmed_in_memory(self):
        self.adjudications[0]["adjudicated_value"] = " 1 "
        resolved, _ = self.merge()
        self.assertEqual(resolved[0]["extraction_noise"], "1")
        self.assertEqual(self.adjudications[0]["adjudicated_value"], " 1 ")

    def test_label_counts_keep_determinate_denominator_and_directions(self):
        resolved, decisions = self.merge()
        counts = summary.final_counts(resolved)
        self.assertEqual(counts["labels"]["determinate"], 1)
        self.assertEqual(counts["labels"]["differs_original"], 1)
        self.assertEqual(counts["labels"]["original_no_clickbait_to_clickbait"], 1)
        self.assertEqual(counts["labels"]["uncertain"], 1)
        self.assertEqual(counts["categories"]["extraction_noise"]["positive"], 1)
        choices = summary.decision_counts(self.a, self.b, decisions)
        self.assertEqual(choices["extraction_noise"]["matches_b"], 1)
        self.assertEqual(choices["proposed_label"]["third_value"], 1)
        self.assertEqual(choices["proposed_label"]["uncertain"], 1)

    def test_agreed_uncertain_is_preserved_without_adjudication(self):
        self.a["a"]["charged_wording"] = self.b["a"]["charged_wording"] = "uncertain"
        resolved, decisions = self.merge()
        self.assertNotIn(("a", "charged_wording"), decisions)
        self.assertEqual(summary.final_counts(resolved)["categories"]["charged_wording"]["uncertain"], 1)

    def test_csv_columns_and_shape_are_checked(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "input.csv"
            path.write_text("id,category\nx,flag,extra\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                summary.read_table(path)
            with self.assertRaises(ValueError):
                summary.read_table(path, summary.ADJUDICATION_COLUMNS)
            path.write_text("id,category\nx\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                summary.read_table(path)

    def test_no_overwrite_guard_runs_before_loading_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            existing = Path(folder)
            for output, resolved in (
                (existing, existing / "new.csv"),
                (existing / "new", existing),
            ):
                with self.assertRaises(FileExistsError):
                    summary.run(Path("missing"), Path("missing.csv"), output, resolved)


if __name__ == "__main__":
    unittest.main()
