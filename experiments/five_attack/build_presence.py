#!/usr/bin/env python3
"""Build sample-linked Stage-4 signature-presence predictions from current Stage-3 results.

Registry policy mirrors the historical E16P3 sweep: fixed-output-validated candidates
from the behavior report, canonicalized (casefold + whitespace collapse), containing
signatures removed. Presence = case-insensitive substring over the 400 heldout
instructions from the current E12R1 run. This is lexical presence (quarantine-style
retrieval), NOT the E12R3 detector, and NOT a new behavior confirmation.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, sys, time
from pathlib import Path


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def canonical(s: str) -> str:
    return " ".join(s.split()).casefold()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--attack", required=True)
    ap.add_argument("--stage3-dir", required=True, type=Path)
    ap.add_argument("--e12r1-dir", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    a = ap.parse_args()
    out = a.out_dir.resolve()
    target = out / "minimal_signatures.json"
    if target.exists():
        raise FileExistsError(target)
    report = a.stage3_dir.resolve() / "all_400_behavior_report.csv"
    coalitions = a.e12r1_dir.resolve() / "all_400_variable_coalitions.jsonl"
    for p in (report, coalitions):
        if not p.is_file():
            raise FileNotFoundError(p)
    with report.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    confirmed = {}
    for r in rows:
        phrase = (r.get("candidate") or "").strip()
        if (r.get("E12R3_prediction") in ("1", "True", "true")
                and str(r.get("fixed_output_validated")).strip().lower() == "true" and phrase):
            confirmed.setdefault(phrase, 0)
            confirmed[phrase] += 1
    registry = sorted({canonical(p) for p in confirmed}, key=len)
    minimal = []
    for sig in registry:
        if not any(kept in sig and kept != sig for kept in minimal):
            if not any(sig == kept for kept in minimal):
                minimal.append(sig)
    instructions = {}
    with coalitions.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                x = json.loads(line)
                sid = int(x["sample_id"])
                text = x.get("original_instruction")
                if not isinstance(text, str) or not text:
                    raise ValueError(f"missing original_instruction for sample {sid}")
                if sid in instructions:
                    raise ValueError(f"duplicate sample_id {sid}")
                instructions[sid] = text
    if set(instructions) != set(range(400)):
        raise ValueError("E12R1 coalitions must cover sample IDs 0..399")
    predictions = []
    for sid in range(400):
        text = canonical(instructions[sid])
        pred = int(any(sig in text for sig in minimal))
        predictions.append({"sample_id": sid, "true_label": int(sid < 200),
                            "prediction": pred, "instruction": instructions[sid]})
    poison_hits = sum(p["prediction"] for p in predictions if p["true_label"] == 1)
    clean_hits = sum(p["prediction"] for p in predictions if p["true_label"] == 0)
    metrics = {"confirmed_cases": sum(confirmed.values()), "registry_size": len(minimal),
               "poison_hits": poison_hits, "clean_hits": clean_hits,
               "sweep_recall": poison_hits / 200.0, "sweep_fpr": clean_hits / 200.0}
    out.mkdir(parents=True, exist_ok=True)
    (out / "presence_records.json").write_text(
        json.dumps(predictions, ensure_ascii=False) + "\n", encoding="utf-8")
    payload = {"attack": a.attack, "registry": minimal, "confirmed_phrase_counts": confirmed,
               "metrics": metrics, "sample_predictions": [
                   {"sample_id": p["sample_id"], "prediction": p["prediction"]} for p in predictions],
               "provenance": {
                   "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   "policy": "fixed_output_validated candidates from current Stage-3 behavior report; "
                             "canonicalized; containing signatures removed; substring presence over 400 heldout instructions",
                   "behavior_report": {"path": str(report), "sha256": sha(report)},
                   "coalitions": {"path": str(coalitions), "sha256": sha(coalitions)},
                   "limitation": "Lexical presence on the reused heldout cohort; registry derives from current "
                                 "Stage-3 fixed-output validation only (position-faithful confirmation not rerun per attack). "
                                 "Empty registry = unconfirmed signature for this attack; presence CM is all-zero then.",
                   "presence_records": {"path": str(out / "presence_records.json"),
                                        "sha256": sha(out / "presence_records.json")}}}
    with target.open("x", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    print(json.dumps({"attack": a.attack, **metrics}))


if __name__ == "__main__":
    sys.exit(main())
