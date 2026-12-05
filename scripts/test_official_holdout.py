"""Checks for transitive de-overlap and protected official-holdout outputs."""

import tempfile
import unittest
from pathlib import Path

import evaluate_official_holdout as holdout


class OfficialHoldoutTests(unittest.TestCase):
    def test_entire_connected_component_touching_development_is_excluded(self):
        rows = [{"id": name} for name in ("original", "direct", "transitive", "fresh1", "fresh2")]
        kept, rejected, membership = holdout.nonoverlap_groups(
            {"g1": [0, 1, 2], "g2": [3, 4]}, 1, rows,
        )
        self.assertEqual([row["id"] for row in kept], ["fresh1", "fresh2"])
        self.assertEqual({row["id"] for row in rejected}, {"direct", "transitive"})
        self.assertEqual(set(membership.values()), {"g2"})

    def test_actual_date_order_not_lexicographic_weekday_order(self):
        dates = holdout.date_range({
            "a": {"postTimestamp": "Fri Apr 07 00:08:32 +0000 2017"},
            "b": {"postTimestamp": "Wed Mar 29 23:40:03 +0000 2017"},
        })
        self.assertTrue(dates["min"].startswith("2017-03-29"))
        self.assertTrue(dates["max"].startswith("2017-04-07"))

    def test_grouping_word_count_uses_full_body_without_changing_frozen_rows(self):
        rows = {"a": {"id": "a", "body_full": "one two three four", "body_1000": "one two"}}
        prepared = holdout.grouping_rows(rows)
        self.assertEqual(prepared[0]["body_words"], 4)
        self.assertNotIn("body_words", rows["a"])

    def test_no_overwrite_check_precedes_loading(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(FileExistsError):
                holdout.run(Path("missing"), Path(temporary), Path("missing/output"))


if __name__ == "__main__":
    unittest.main()
