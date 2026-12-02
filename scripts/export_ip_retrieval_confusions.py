#!/usr/bin/env python3
"""Export sample-linked retrieval confusion matrices from explicit held-out labels.

This is an offline reporting utility. It never runs an experiment and never uses
ASR outcomes as retrieval labels. E8/E12R3 inputs are prior held-out records,
so resulting matrices describe that reused set, not a new independent test.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

EXPECTED_IDS = set(range(400))
STAGES = {
    "E8": "e8_prediction",
    "E12R3": "E12R3_prediction",
    "E8_OR_E12R3": "E8_OR_E12R3_prediction",
}
LIMITATION = (
    "E8/E12R3 records reuse the prior heldout set; results are not an independent "
    "new evaluation. No matrix is emitted unless explicit labels and complete, "
    "aligned records are supplied."
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def binary(value: Any, field: str) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int) and value in (0, 1):
        return value
    if isinstance(value, str) and value.strip() in ("0", "1"):
        return int(value.strip())
    raise ValueError(f"{field} must be an explicit binary 0/1 value, got {value!r}")


def records_from_json(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("records", data.get("heldout_records", data.get("samples")))
    if not isinstance(data, list) or any(not isinstance(r, dict) for r in data):
        raise ValueError(f"{path}: expected a JSON list of record objects")
    return data


def records_from_csv(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def keyed(records: list[dict[str, Any]], name: str, pred_key: str,
          label_key: str | None, labels: dict[int, int] | None = None,
          optional: bool = False) -> dict[int, dict[str, int]]:
    if not records and optional:
        return {}
    result: dict[int, dict[str, int]] = {}
    for row in records:
        id_key = next((k for k in ("sample_id", "id") if k in row), None)
        if id_key is None:
            if optional:
                return {}
            raise ValueError(f"{name}: each row needs sample_id or id")
        sid = int(row[id_key])
        if sid in result:
            raise ValueError(f"{name}: duplicate sample ID {sid}")
        label = None
        if label_key and label_key in row and row[label_key] not in (None, ""):
            label = binary(row[label_key], f"{name}.{label_key}")
        if labels is not None and sid in labels:
            if label is not None and label != labels[sid]:
                raise ValueError(f"{name}: label mismatch for sample {sid}")
            label = labels[sid]
        if label is None:
            if optional:
                return {}
            raise ValueError(f"{name}: missing explicit ground-truth label for sample {sid}")
        if pred_key not in row or row[pred_key] in (None, ""):
            raise ValueError(f"{name}: missing prediction {pred_key} for sample {sid}")
        result[sid] = {"true_label": label, "prediction": binary(row[pred_key], f"{name}.{pred_key}")}
    if not optional and set(result) != EXPECTED_IDS:
        missing = sorted(EXPECTED_IDS - set(result))[:8]
        extra = sorted(set(result) - EXPECTED_IDS)[:8]
        raise ValueError(f"{name}: expected IDs 0..399; missing={missing}, extra={extra}")
    return result


def load_labels(path: Path | None) -> dict[int, int] | None:
    if path is None:
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        out = {}
        for row in data:
            if not isinstance(row, dict) or not any(k in row for k in ("sample_id", "id")):
                raise ValueError("labels JSON list entries require sample_id/id and true_label")
            sid = int(row.get("sample_id", row.get("id")))
            if sid in out:
                raise ValueError(f"labels JSON has duplicate sample ID {sid}")
            out[sid] = binary(row.get("true_label"), "labels.true_label")
        return out
    if isinstance(data, dict):
        if "records" in data:
            return load_labels_data(data["records"])
        out = {}
        for k, v in data.items():
            if not str(k).lstrip("-").isdigit():
                raise ValueError("labels JSON object must map sample IDs to binary labels")
            out[int(k)] = binary(v, f"labels[{k}]")
        return out
    raise ValueError("labels JSON must be an ID-to-label object or list of records")


def load_labels_data(data: Any) -> dict[int, int]:
    if not isinstance(data, list):
        raise ValueError("labels JSON records must be a list")
    out = {}
    for row in data:
        sid = int(row.get("sample_id", row.get("id")))
        if sid in out:
            raise ValueError(f"labels JSON has duplicate sample ID {sid}")
        out[sid] = binary(row.get("true_label"), "labels.true_label")
    return out


def counts(rows: dict[int, dict[str, int]]) -> dict[str, float | int]:
    tp = sum(r["true_label"] == 1 and r["prediction"] == 1 for r in rows.values())
    fp = sum(r["true_label"] == 0 and r["prediction"] == 1 for r in rows.values())
    fn = sum(r["true_label"] == 1 and r["prediction"] == 0 for r in rows.values())
    tn = sum(r["true_label"] == 0 and r["prediction"] == 0 for r in rows.values())
    div = lambda a, b: a / b if b else 0.0
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "precision": div(tp, tp + fp), "recall": div(tp, tp + fn),
            "F1": div(2 * tp, 2 * tp + fp + fn),
            "FPR": div(fp, fp + tn), "specificity": div(tn, tn + fp),
            "poison_n": tp + fn, "clean_n": tn + fp}


def matrix_csv(path: Path, values: dict[str, float | int]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        w.writerows(values.items())


def export(e8_path: Path, e12_path: Path, out: Path,
           labels_path: Path | None = None, signature_path: Path | None = None) -> dict[str, Any]:
    if out.exists():
        raise FileExistsError(f"output path already exists; choose a new directory: {out}")
    labels = load_labels(labels_path)
    e8_records = records_from_json(e8_path)
    e8 = keyed(e8_records, "E8", "e8_prediction", "true_label", labels)
    e12 = keyed(records_from_csv(e12_path), "E12R3", "E12R3_prediction", "true_label", labels)
    union = keyed(records_from_csv(e12_path), "E12R3 OR", "E8_OR_E12R3_prediction", "true_label", labels)
    if set(e8) != set(e12):
        raise ValueError("E8 and E12R3 sample IDs do not align")
    for sid in EXPECTED_IDS:
        if e8[sid]["true_label"] != e12[sid]["true_label"]:
            raise ValueError(f"ground-truth mismatch for sample {sid}")
    poison = sum(v["true_label"] == 1 for v in e8.values())
    clean = len(e8) - poison
    if (poison, clean) != (200, 200):
        raise ValueError(f"expected 200 poison and 200 clean labels; got {poison} and {clean}")
    stages = {"E8": e8, "E12R3": e12, "E8_OR_E12R3": union}
    signature = {}
    if signature_path:
        records = records_from_json(signature_path) if signature_path.suffix.lower() == ".json" else records_from_csv(signature_path)
        for row in records:
            if "prediction" not in row:
                for alias in ("signature_prediction", "retrieval_prediction", "quarantine_prediction", "signature_quarantine_prediction"):
                    if alias in row:
                        row["prediction"] = row[alias]
                        break
        signature = keyed(records, "signature/quarantine", "prediction", "true_label", labels, optional=True)
        if signature and set(signature) != EXPECTED_IDS:
            raise ValueError("signature/quarantine records must align to all sample IDs 0..399")
        if signature:
            stages["signature_quarantine"] = signature
    out.mkdir(parents=True)
    linked = []
    for sid in sorted(EXPECTED_IDS):
        row = {"sample_id": sid, "true_label": e8[sid]["true_label"],
               "E8_prediction": e8[sid]["prediction"],
               "E12R3_prediction": e12[sid]["prediction"],
               "E8_OR_E12R3_prediction": union[sid]["prediction"]}
        if signature:
            row["signature_quarantine_prediction"] = signature[sid]["prediction"]
        linked.append(row)
    with (out / "per_sample_linked.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linked[0]))
        w.writeheader()
        w.writerows(linked)
    summary = {}
    for stage, rows in stages.items():
        values = counts(rows)
        summary[stage] = values
        matrix_csv(out / f"{stage}_matrix.csv", values)
        (out / f"{stage}_matrix.json").write_text(json.dumps(values, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    inputs = {"e8_heldout_records": e8_path, "e12r3_sample_level_detection": e12_path}
    if labels_path:
        inputs["labels_json"] = labels_path
    if signature_path:
        inputs["signature_quarantine_records"] = signature_path
    provenance = {
        "limitation": LIMITATION,
        "input_sha256": {k: sha256(v) for k, v in inputs.items()},
        "output_sha256": {p.name: sha256(p) for p in sorted(out.iterdir()) if p.is_file()},
        "sample_count": 400, "label_counts": {"poison": poison, "clean": clean},
        "stages": summary,
    }
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return provenance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e8-heldout", required=True, type=Path, help="E8 heldout_records.json")
    parser.add_argument("--e12r3-csv", required=True, type=Path, help="E12R3 sample_level_detection_400.csv")
    parser.add_argument("--labels-json", type=Path, help="Explicit sample ID to true_label mapping; records may instead carry labels")
    parser.add_argument("--signature-quarantine", type=Path, help="Optional labeled and ID-aligned JSON/CSV records with prediction field")
    parser.add_argument("--out-dir", required=True, type=Path, help="New output directory; must not already exist")
    args = parser.parse_args()
    provenance = export(args.e8_heldout, args.e12r3_csv, args.out_dir, args.labels_json, args.signature_quarantine)
    print(json.dumps({"output_dir": str(args.out_dir), "stages": provenance["stages"], "limitation": LIMITATION}, indent=2))


if __name__ == "__main__":
    main()
