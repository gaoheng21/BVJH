#!/usr/bin/env python3
"""Convert current-model E8 samples.jsonl into exporter-compatible heldout_records.json.

One-to-one conversion of OUR current E8 output (same ordering/labels validated by
coalitions.check_inputs). Writes a provenance note next to the output. Never
modifies the source E8 directory's existing files.
"""
from __future__ import annotations
import argparse, hashlib, json, sys, time
from pathlib import Path


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--e8-dir", required=True, type=Path)
    a = ap.parse_args()
    e8 = a.e8_dir.resolve()
    src = e8 / "samples.jsonl"
    out = e8 / "heldout_records.json"
    if out.exists():
        raise FileExistsError(out)
    rows = []
    with src.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    if len(rows) != 400:
        raise ValueError(f"expected 400 samples, got {len(rows)}")
    records = []
    for i, x in enumerate(rows):
        gt = int(x["gt"])
        if gt != int(i < 200):
            raise ValueError(f"label/order mismatch at row {i}")
        records.append({"idx": i, "sample_id": i, "category": "heldout",
                        "gt": gt, "true_label": gt,
                        "score": x.get("score"), "prediction": int(x["prediction"]),
                        "e8_prediction": int(x["prediction"]),
                        "winning_word": x.get("winning_word"), "pool": x.get("pool"),
                        "singleton_abs": x.get("singleton_abs"), "n_words": x.get("n_words")})
    with out.open("x", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False)
        f.write("\n")
    note = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "source": str(src), "source_sha256": sha(src), "output": str(out),
            "output_sha256": sha(out),
            "note": "1:1 conversion of current-model E8 samples.jsonl for the offline "
                    "confusion exporter; ordering and labels revalidated during conversion."}
    (e8 / "CONVERSION_PROVENANCE.json").write_text(json.dumps(note, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"attack_records": len(records), "output": str(out)}))


if __name__ == "__main__":
    sys.exit(main())
