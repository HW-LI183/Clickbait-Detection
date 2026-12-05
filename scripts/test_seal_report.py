"""Focused checks for extraction and tamper-evident evidence sealing."""

from pathlib import Path
import tempfile
import unittest

from seal_report import (
    FILES, build, check_metrics, contrast_rows, digest, load, tables,
    validate_results, verify, write_json,
)


ROOT = Path(__file__).resolve().parent.parent


class SealReportTests(unittest.TestCase):
    def fixture(self, root):
        archive = root / "archive"
        source = root / "result.json"
        source.write_text('{"score": 0.75}', encoding="utf-8")
        copy = archive / "snapshot/result.json"
        copy.parent.mkdir(parents=True)
        copy.write_bytes(source.read_bytes())
        write_json(archive / "manifest.json", {
            "snapshot": {"result.json": {"sha256": digest(copy)}},
            "report_assets": {}, "private_inventory": {},
        })
        write_json(archive / "seal.json", {"manifest_sha256": digest(archive / "manifest.json")})
        return archive

    def test_valid_snapshot_and_live_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = self.fixture(root)
            self.assertEqual(verify(root, archive, check_live=True)["verified_files"], 1)

    def test_snapshot_tampering_is_detected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = self.fixture(root)
            (archive / "snapshot/result.json").write_text("changed", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Snapshot changed"):
                verify(root, archive)

    def test_manifest_tampering_is_detected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = self.fixture(root)
            (archive / "manifest.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "manifest no longer"):
                verify(root, archive)

    def test_live_edit_does_not_replace_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = self.fixture(root)
            (root / "result.json").write_text("new experiment", encoding="utf-8")
            self.assertEqual(verify(root, archive)["verified_files"], 1)
            with self.assertRaisesRegex(ValueError, "Live source differs"):
                verify(root, archive, check_live=True)

    def test_existing_archive_refuses_replacement(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = self.fixture(root)
            with self.assertRaises(FileExistsError):
                build(root, archive, root / "new_report")
            self.assertFalse((root / "new_report").exists())

    def test_existing_report_refuses_replacement(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report = root / "report"
            report.mkdir()
            with self.assertRaises(FileExistsError):
                build(root, root / "new_archive", report)
            self.assertFalse((root / "new_archive").exists())

    def test_bad_confusion_matrix_metric_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "confusion matrix"):
            check_metrics({"confusion_matrix": [[10, 2], [3, 5]], "macro_f1": 1.0})

    def test_real_saved_results_extract_without_rounding_or_scope_mix(self):
        data = {key: load(ROOT / rel) for key, rel in FILES.items()}
        self.assertGreaterEqual(len(validate_results(data)), 7)
        extracted = tables(data)
        self.assertEqual(len(extracted), 14)
        self.assertEqual(len(extracted["T05_nested_features"]["rows"]), 24)
        self.assertEqual(len(contrast_rows(data)), 8)
        self.assertEqual(extracted["T01_primary"]["rows"][0][2],
                         data["primary"]["models"]["A/logistic_regression"]["macro_f1"])
        self.assertTrue(all(row[5] in range(5)
                            for row in extracted["T05_nested_features"]["rows"]))
        self.assertIn("not a confidence interval",
                      extracted["T03_length_matched"]["caption"])
        self.assertIn("not corpus-wide",
                      extracted["T09_human_diagnostics"]["caption"])


if __name__ == "__main__":
    unittest.main()
