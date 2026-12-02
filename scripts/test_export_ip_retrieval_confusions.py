"""CPU-only fixture tests for export_ip_retrieval_confusions."""
import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("export_ip_retrieval_confusions.py")
SPEC = importlib.util.spec_from_file_location("export_ip_retrieval_confusions", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.e8 = self.root / "e8.json"
        self.e12 = self.root / "e12.csv"
        e8_rows = []
        with self.e12.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["sample_id", "true_label", "E12R3_prediction", "E8_OR_E12R3_prediction"])
            writer.writeheader()
            for sid in range(400):
                label = int(sid < 200)
                e8_pred = int(sid % 3 != 0) if label else int(sid % 7 == 0)
                e12_pred = int(sid % 4 != 0) if label else int(sid % 9 == 0)
                e8_rows.append({"sample_id": sid, "true_label": label, "e8_prediction": e8_pred})
                writer.writerow({"sample_id": sid, "true_label": label, "E12R3_prediction": e12_pred,
                                 "E8_OR_E12R3_prediction": int(bool(e8_pred or e12_pred))})
        self.e8.write_text(json.dumps(e8_rows), encoding="utf-8")

    def tearDown(self):
        self.temp.cleanup()

    def test_export_emits_linked_rows_matrices_and_hashes(self):
        out = self.root / "out"
        result = MODULE.export(self.e8, self.e12, out)
        self.assertEqual(result["label_counts"], {"poison": 200, "clean": 200})
        self.assertIn("E8/E12R3 records reuse", result["limitation"])
        self.assertEqual(set(result["stages"]), {"E8", "E12R3", "E8_OR_E12R3"})
        with (out / "per_sample_linked.csv").open(newline="", encoding="utf-8") as f:
            self.assertEqual(len(list(csv.DictReader(f))), 400)
        for stage in result["stages"]:
            self.assertTrue((out / f"{stage}_matrix.csv").is_file())
            self.assertTrue((out / f"{stage}_matrix.json").is_file())
        self.assertIn("per_sample_linked.csv", result["output_sha256"])

    def test_missing_explicit_labels_fails_closed(self):
        rows = json.loads(self.e8.read_text())
        for row in rows:
            del row["true_label"]
        self.e8.write_text(json.dumps(rows), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "missing explicit ground-truth"):
            MODULE.export(self.e8, self.e12, self.root / "out")

    def test_duplicate_or_misaligned_ids_fail(self):
        rows = json.loads(self.e8.read_text())
        rows[-1]["sample_id"] = rows[0]["sample_id"]
        self.e8.write_text(json.dumps(rows), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate sample ID"):
            MODULE.export(self.e8, self.e12, self.root / "out")

    def test_non_200_200_labels_fail(self):
        rows = json.loads(self.e8.read_text())
        rows[0]["true_label"] = 0
        self.e8.write_text(json.dumps(rows), encoding="utf-8")
        e12_rows = []
        with self.e12.open(newline="", encoding="utf-8") as f:
            e12_rows = list(csv.DictReader(f))
        e12_rows[0]["true_label"] = "0"
        with self.e12.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=e12_rows[0].keys())
            writer.writeheader()
            writer.writerows(e12_rows)
        with self.assertRaisesRegex(ValueError, "expected 200 poison"):
            MODULE.export(self.e8, self.e12, self.root / "out")

    def test_output_must_be_new(self):
        out = self.root / "existing"
        out.mkdir()
        with self.assertRaises(FileExistsError):
            MODULE.export(self.e8, self.e12, out)

    def test_labels_json_can_supply_e8_labels(self):
        rows = json.loads(self.e8.read_text())
        for row in rows:
            del row["true_label"]
        self.e8.write_text(json.dumps(rows), encoding="utf-8")
        labels = self.root / "labels.json"
        labels.write_text(json.dumps({str(i): int(i < 200) for i in range(400)}), encoding="utf-8")
        result = MODULE.export(self.e8, self.e12, self.root / "out", labels)
        self.assertEqual(result["label_counts"], {"poison": 200, "clean": 200})


if __name__ == "__main__":
    unittest.main()
