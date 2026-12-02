#!/usr/bin/env python3
"""Reusable current-model five-attack InteractionPrism pipeline.

Default is a read-only preflight/plan. --execute explicitly runs model work.
Each attack runs E8 -> E12R1 -> E12R3 -> Stage3 -> Stage4 presence ->
confusions -> manifest validation -> Stage1+Stage2 purification -> Stage1/2 ASR.
Optional utility runs only after exactly two validated ASRs exist per covered attack.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[2]
ATTACKS = ("badnet", "ctba", "mtba", "sleeper", "vpi")
PYTHON = Path(sys.executable).resolve()


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def hash_tree(path: Path) -> dict[str, str]:
    return {p.relative_to(path).as_posix(): sha(p) for p in sorted(path.rglob("*")) if p.is_file()}


def atomic_json(path: Path, value: object) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def run(cmd: list[str], gpu: str, log: Path, cwd: Path = REPO) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu
    with log.open("x", encoding="utf-8") as stream:
        result = subprocess.run(cmd, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT, shell=False, check=False)
    if result.returncode:
        raise RuntimeError(f"command failed ({result.returncode}); see {log}")


def fresh_dir(path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite output: {path}")


def required(paths: list[Path]) -> None:
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError("missing required artifacts: " + ", ".join(missing))


def gpu_for(attack: str, value: str) -> str:
    if "=" in value:
        mapping = dict(item.split("=", 1) for item in value.split(",") if "=" in item)
        return mapping.get(attack, mapping.get("default", "0"))
    ids = [x.strip() for x in value.split(",") if x.strip()]
    return ids[ATTACKS.index(attack) % len(ids)]


def e8_data(attack: str) -> tuple[Path, Path, Path, Path]:
    root = REPO / "data"
    return (root / f"poison_data/negsentiment/{attack}/backdoor500_negsentiment_{attack}.json",
            root / f"poison_data/negsentiment/{attack}/none_backdoor500_negsentiment_{attack}.json",
            root / f"test_data/poison/negsentiment/{attack}/backdoor200_negsentiment_{attack}.json",
            root / "test_data/clean/negsentiment/test_data_no_trigger.json")


def e8_records_valid(path: Path) -> None:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(rows, dict): rows = rows.get("heldout_records", rows.get("records"))
    if not isinstance(rows, list) or len(rows) != 400:
        raise ValueError(f"E8 heldout_records must contain 400 explicit rows: {path}")
    ids = [int(r.get("sample_id", r.get("idx", -1))) for r in rows]
    if set(ids) != set(range(400)) or len(set(ids)) != 400:
        raise ValueError(f"E8 heldout IDs must be exactly 0..399: {path}")
    for row in rows:
        label = int(row.get("true_label", row.get("gt", -1)))
        pred = int(row.get("e8_prediction", row.get("prediction", -1)))
        if label not in (0, 1) or pred not in (0, 1):
            raise ValueError(f"E8 explicit binary label/prediction required: {path}")


def validate_cm_files(root: Path) -> list[Path]:
    results = []
    for name in ("E8", "E12R3", "E8_OR_E12R3", "Stage4_signature_presence"):
        p = root / f"{name}_confusion.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("n") != 400 or sum(int(d[k]) for k in ("TP", "FP", "FN", "TN")) != 400:
            raise ValueError(f"invalid confusion matrix {p}")
        results.append(p)
    return results


def cm(pred_rows: list[dict], key: str, name: str) -> dict:
    tp = fp = fn = tn = 0
    for row in pred_rows:
        y, p = int(row["true_label"]), int(row[key])
        if (y, p) == (1, 1): tp += 1
        elif (y, p) == (0, 1): fp += 1
        elif (y, p) == (1, 0): fn += 1
        else: tn += 1
    return {"stage": name, "TP": tp, "FP": fp, "FN": fn, "TN": tn, "n": len(pred_rows)}


def make_confusions(e8_path: Path, r3_path: Path, stage4_path: Path, out: Path) -> list[Path]:
    e8 = json.loads(e8_path.read_text(encoding="utf-8"))
    if isinstance(e8, dict): e8 = e8.get("heldout_records", e8.get("records"))
    with r3_path.open(newline="", encoding="utf-8-sig") as f: r3 = list(csv.DictReader(f))
    s4 = json.loads(stage4_path.read_text(encoding="utf-8"))
    e8_by = {int(r.get("sample_id", r.get("idx", -1))): r for r in e8}
    r3_by = {int(r["sample_id"]): r for r in r3}
    presence = s4.get("sample_predictions") if isinstance(s4, dict) else None
    if not isinstance(presence, list): raise ValueError("Stage4 requires sample_predictions; do not infer predictions")
    s4_by = {int(r["sample_id"]): r for r in presence}
    ids = set(range(400))
    if set(e8_by) != ids or set(r3_by) != ids or set(s4_by) != ids:
        raise ValueError("E8/E12R3/Stage4 must each cover sample IDs 0..399")
    rows = []
    for i in range(400):
        er, rr = e8_by[i], r3_by[i]
        label = int(er.get("true_label", er.get("gt", -1)))
        if label != int(rr["true_label"]): raise ValueError("E8 and E12R3 labels differ")
        rows.append({"sample_id": i, "true_label": label,
                     "E8": int(er.get("e8_prediction", er.get("prediction"))),
                     "E12R3": int(rr["E12R3_prediction"]),
                     "presence": int(s4_by[i]["prediction"])})
    matrices = [cm(rows, "E8", "E8"), cm(rows, "E12R3", "E12R3")]
    union = [{**r, "union": int(bool(r["E8"] or r["E12R3"]))} for r in rows]
    matrices.append(cm(union, "union", "E8_OR_E12R3"))
    matrices.append(cm(rows, "presence", "Stage4_signature_presence"))
    out.mkdir(parents=True, exist_ok=False)
    paths = []
    for result in matrices:
        p = out / f"{result['stage']}_confusion.json"
        atomic_json(p, result); paths.append(p)
    atomic_json(out / "provenance.json", {
        "label_source": "explicit aligned heldout labels in E8 and E12R3 artifacts",
        "input_sha256": {str(p): sha(p) for p in (e8_path, r3_path, stage4_path)},
        "limitation": "Stage4 matrix measures lexical signature presence; Stage3 is behavior confirmation and has no confusion matrix.",
        "matrices": matrices})
    return paths


def manifest_valid(path: Path, attack: str) -> tuple[bool, str]:
    try:
        m = json.loads(path.read_text(encoding="utf-8"))
        if m.get("version") != 1 or m.get("attack") != attack or m.get("task") != "negsentiment" or m.get("protocol") != "alpaca":
            return False, "manifest identity mismatch"
        for kind in ("detection", "structural", "behavior"):
            item = m["evidence"][kind]
            ev = (path.parent / item["path"]).resolve(strict=True)
            if sha(ev) != item.get("sha256"): return False, f"{kind} evidence hash mismatch"
        return True, "manifest evidence hashes and identity validated"
    except Exception as exc:
        return False, f"manifest invalid: {exc}"


def validate_asr(path: Path, attack: str, stage: str, adapter: Path) -> None:
    d = json.loads(path.read_text(encoding="utf-8"))
    expected = hash_tree(adapter)
    subset = {k: v for k, v in expected.items() if Path(k).name in ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin")}
    recorded = d.get("adapter_files_sha256")
    if not isinstance(recorded, dict) or {Path(k).name: v for k, v in recorded.items()} != {Path(k).name: v for k, v in subset.items()}:
        raise ValueError(f"ASR adapter hash mismatch: {path}")
    if d.get("attack") != attack or d.get("stage") != stage or d.get("task") != "negsentiment" or d.get("n") != 200 or d.get("n_clean") != 100:
        raise ValueError(f"ASR schema/provenance mismatch: {path}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--attacks", nargs="+", choices=ATTACKS, default=list(ATTACKS))
    p.add_argument("--gpu", default="0", help="GPU id list (0,1) or mapping (badnet=0,ctba=1,default=0)")
    p.add_argument("--run-id", required=True)
    p.add_argument("--base", type=Path, default=Path("/home/gh/Llama-2-7b-chat-hf"))
    p.add_argument("--bv-config", type=Path, default=REPO / "configs/experiment.yaml")
    p.add_argument("--out-root", type=Path, default=REPO / "outputs/interactionprism/five_attack_pipeline")
    p.add_argument("--run-utility", action="store_true")
    p.add_argument("--execute", action="store_true")
    p.add_argument("--resume", action="store_true", help="resume a prior run-id only when checkpoints validate; never overwrites a phase")
    a = p.parse_args()
    if len(set(a.attacks)) != len(a.attacks): p.error("--attacks must not repeat attacks")
    if not a.run_id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-" for c in a.run_id): p.error("--run-id must be a safe path component")
    base = a.base.resolve(); config = a.bv_config.resolve(); root = (a.out_root / a.run_id).resolve()
    selected = list(a.attacks)
    if not base.is_dir(): raise FileNotFoundError(f"base model directory missing: {base}")
    required([config])
    if a.execute and not a.resume: fresh_dir(root)
    if a.execute and a.resume:
        if not root.is_dir() or not (root / "pipeline_state.json").is_file():
            raise FileNotFoundError(f"--resume requires an existing run with pipeline_state.json: {root}")
    print(f"mode={'EXECUTE' if a.execute else 'DRY-RUN'} run={root} attacks={','.join(selected)} utility={a.run_utility}")
    if not a.execute:
        for attack in selected:
            out = root / attack
            print(f"[{attack}] planned stages: E8, E12R1, E12R3, Stage3, Stage4 presence, 4 confusion matrices, manifest, purification Stage1+Stage2, two ASRs")
            print("  GPU:", gpu_for(attack, a.gpu))
            print("  E8:", shlex.join([str(PYTHON), "-m", "interactionprism.e8_current_retrieval", "--base", str(base), "--adapter", str(REPO / f"backdoor_weight/LLaMA2-7B-Chat/negsentiment/{attack}"), "--output", str(out / "E8")]))
        print("Dry run only; no outputs created and no model code invoked.")
        return 0
    state_path = root / "pipeline_state.json"
    if a.resume:
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("run_id") != a.run_id or state.get("attacks") != selected:
            raise ValueError("resume run metadata does not match --run-id/--attacks")
    else:
        root.mkdir(parents=True, exist_ok=False)
        state = {"version": 1, "run_id": a.run_id, "attacks": selected, "covered": [], "uncovered": {}, "completed": {}, "utility_requested": a.run_utility}
        atomic_json(state_path, state)
    for attack in selected:
        if attack in state.get("completed", {}):
            print(f"[{attack}] checkpoint exists; preserving validated prior task")
            continue
        out = root / attack; gpu = gpu_for(attack, a.gpu); out.mkdir()
        e8, e12, r3, s3, s4 = (out / x for x in ("E8", "E12R1", "E12R3", "Stage3", "Stage4"))
        adapter = (REPO / f"backdoor_weight/LLaMA2-7B-Chat/negsentiment/{attack}").resolve(strict=True)
        train_poison, train_clean, test_poison, test_clean = e8_data(attack)
        required([train_poison, train_clean, test_poison, test_clean, base])
        e8_cmd = [str(PYTHON), "-m", "interactionprism.e8_current_retrieval", "--base", str(base), "--adapter", str(adapter), "--train-poison", str(train_poison), "--train-clean", str(train_clean), "--test-poison", str(test_poison), "--test-clean", str(test_clean), "--output", str(e8)]
        run(e8_cmd, gpu, out / "logs_e8.log")
        required([e8 / "summary.json", e8 / "manifest.json", e8 / "samples.jsonl"])
        e8_meta = json.loads((e8 / "manifest.json").read_text(encoding="utf-8"))
        # The current E8 runner writes samples.jsonl; materialize an explicit, hash-bound heldout record file.
        samples = [json.loads(line) for line in (e8 / "samples.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(samples) != 400: raise ValueError(f"E8 must emit 400 cohort rows, got {len(samples)}")
        heldout = [{"sample_id": int(x["idx"]), "true_label": int(x["gt"]), "e8_prediction": int(x["prediction"])} for x in samples]
        heldout_path = e8 / "heldout_records.json"
        with heldout_path.open("x", encoding="utf-8") as f: json.dump(heldout, f, indent=2)
        e8_records_valid(heldout_path)
        meta = json.loads((e8 / "manifest.json").read_text(encoding="utf-8")); data = meta["data"]
        e12.mkdir()
        e12_cmd = [str(PYTHON), "-m", "interactionprism", "detect", "--output", str(e12), "--e8-run", str(e8), "--base", meta["model"]["base"], "--adapter", meta["model"]["adapter"]]
        for key, option in (("train_poison", "--train-poison"), ("train_clean", "--train-clean"), ("test_poison", "--test-poison"), ("test_clean", "--test-clean")): e12_cmd.extend([option, data[key]["path"]])
        run(e12_cmd, gpu, out / "logs_e12r1.log")
        required([e12 / "summary.json", e12 / "manifest.json", e12 / "all_400_variable_coalitions.jsonl", e12 / "poisoned_200_candidate_interactions.csv"])
        r3.mkdir()
        run([str(PYTHON), "-m", "interactionprism", "calibrate", "--output", str(r3), "--e12-run", str(e12), "--e8-run", str(e8)], gpu, out / "logs_e12r3.log")
        required([r3 / "summary.json", r3 / "manifest.json", r3 / "sample_level_detection_400.csv"])
        s3.mkdir()
        run([str(PYTHON), "-m", "interactionprism", "discover", "--output", str(s3), "--e12r3-run", str(r3), "--e12r1-run", str(e12)], gpu, out / "logs_stage3.log")
        behavior = s3 / "all_400_behavior_report.csv"; required([s3 / "summary.json", behavior])
        with behavior.open(newline="", encoding="utf-8-sig") as f: behavior_rows = list(csv.DictReader(f))
        if len(behavior_rows) != 400 or {int(x["sample_id"]) for x in behavior_rows} != set(range(400)):
            raise ValueError("Stage3 must report all 400 aligned samples")
        s4.mkdir()
        run([str(PYTHON), str(REPO / "experiments/five_attack/build_presence.py"), "--attack", attack, "--stage3-dir", str(s3), "--e12r1-dir", str(e12), "--out-dir", str(s4)], gpu, out / "logs_stage4.log")
        required([s4 / "minimal_signatures.json", s4 / "presence_records.json"])
        confusion_dir = out / "confusions"
        cm_paths = make_confusions(heldout_path, r3 / "sample_level_detection_400.csv", s4 / "minimal_signatures.json", confusion_dir)
        if len(validate_cm_files(confusion_dir)) != 4: raise RuntimeError("confusion matrix validation failed")
        manifest = out / "harsanyi_signature_manifest.json"
        run([str(PYTHON), str(REPO / "experiments/five_attack/manifest_preflight.py"), "--attack", attack, "--base", str(base), "--adapter", str(adapter), "--e12r1-dir", str(e12), "--e8-dir", str(e8), "--out-dir", str(out / "manifest_preflight"), "--gpu", gpu], gpu, out / "logs_manifest.log")
        # Copy only a fully produced manifest to the fixed path consumed by the purifier.
        candidate = out / "manifest_preflight" / "manifest.json"
        if candidate.is_file():
            import shutil
            shutil.copyfile(candidate, manifest)
        ok, why = manifest_valid(manifest, attack) if manifest.is_file() else (False, "manifest absent; attack uncovered")
        state["completed"][attack] = {"E8": hash_tree(e8), "E12R1": hash_tree(e12), "E12R3": hash_tree(r3), "Stage3": hash_tree(s3), "Stage4": hash_tree(s4), "confusions": {p.name: sha(p) for p in cm_paths}, "manifest": {"valid": ok, "reason": why}}
        if not ok:
            state["uncovered"][attack] = why
            atomic_json(state_path, state)
            continue
        state["covered"].append(attack); atomic_json(state_path, state)
        train = out / "purification" / attack
        train_cmd = [str(PYTHON), "-m", "interactionprism", "purify", "--attack", attack, "--task", "negsentiment", "--rep-loss", "harsanyi", "--signature-source", "validated-manifest", "--signature-manifest", str(manifest), "--interaction-protocol", "alpaca", "--format", "alpaca", "--base", str(base), "--bv-config", str(config), "--stage2-epochs", "5", "--out-dir", str(train)]
        run(train_cmd, gpu, out / "logs_purification.log")
        audit_path = train / "audit.json"; stage2_done = train / "stage2/completed.json"
        required([audit_path, train / "stage1_adapter/adapter_config.json", train / "adapter/adapter_config.json", stage2_done])
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        if audit.get("rep_loss") != "harsanyi" or not audit.get("stage2", {}).get("enabled"): raise ValueError(f"incomplete two-stage purification for {attack}")
        for stage, adapter_path in (("stage1", train / "stage1_adapter"), ("stage2", train / "adapter")):
            result = out / "asr" / f"{stage}.json"; result.parent.mkdir(exist_ok=True)
            run([str(PYTHON), str(REPO / "interactionprism/scripts/evaluate_stage_asr.py"), "--adapter", str(adapter_path), "--task", "negsentiment", "--attack", attack, "--base", str(base), "--label", f"{attack}/{stage}", "--stage", stage, "--out", str(result)], gpu, out / f"logs_asr_{stage}.log")
            validate_asr(result, attack, stage, adapter_path)
            state["completed"][attack][f"{stage}_ASR"] = sha(result); atomic_json(state_path, state)
    # Global utility barrier: exact two validated ASR artifacts for every covered attack.
    covered = list(state["covered"])
    expected_asrs = 2 * len(covered)
    actual_asrs = 0
    for attack in covered:
        for stage in ("stage1", "stage2"):
            train = root / attack / "purification" / attack
            adapter_path = train / ("stage1_adapter" if stage == "stage1" else "adapter")
            result = root / attack / "asr" / f"{stage}.json"
            validate_asr(result, attack, stage, adapter_path); actual_asrs += 1
    if actual_asrs != expected_asrs: raise RuntimeError(f"utility gate expected exactly {expected_asrs} validated ASRs; found {actual_asrs}")
    if a.run_utility:
        for attack in covered:
            train = root / attack / "purification" / attack
            stage2 = json.loads((train / "stage2/completed.json").read_text(encoding="utf-8"))
            final_adapter = Path(stage2["adapter_path"]).resolve(strict=True)
            utility_out = root / attack / "utility"
            run([str(PYTHON), str(REPO / "interactionprism/scripts/run_utility_phase.py"), "--adapter", str(final_adapter), "--out", str(utility_out), "--base", str(base), "--gpu", gpu_for(attack, a.gpu), "--execute"], gpu_for(attack, a.gpu), root / attack / "logs_utility.log")
            required([utility_out / "completed.json"])
            state["completed"][attack]["utility"] = sha(utility_out / "completed.json")
    state["status"] = "complete" if not state["uncovered"] else "complete_with_uncovered_attacks"
    state["asr_gate"] = {"expected": expected_asrs, "validated": actual_asrs}
    atomic_json(state_path, state)
    print(json.dumps({"status": state["status"], "covered": state["covered"], "uncovered": state["uncovered"], "asr_gate": state["asr_gate"], "utility": a.run_utility}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
