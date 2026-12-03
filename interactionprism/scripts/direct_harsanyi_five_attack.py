#!/usr/bin/env python3
"""Prepare or explicitly execute isolated five-attack InteractionPrism phases.

Default invocation only prints readiness and commands. Each phase is explicitly
selected and must be re-invoked after its prerequisites have completed. Stage 3
behavior confirmation and Stage 4 lexical presence are not detector confusion
matrices. Matrices are emitted separately for E8, E12R3, and signature presence.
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

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "outputs/interactionprism/direct_harsanyi_five_attack"
ATTACKS = ("badnet", "ctba", "mtba", "sleeper", "vpi")
BASE = Path("/home/gh/Llama-2-7b-chat-hf")
E8_DEFAULT = REPO / "outputs/interactionprism/e8_runs/E8R1_20261111_082944_1039497"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run(cmd: list[str], gpu: str, log: Path) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu
    with log.open("x", encoding="utf-8") as f:
        result = subprocess.run(cmd, cwd=REPO, env=env, stdout=f, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"phase command failed ({result.returncode}); see {log}")


def expected(root: Path, attack: str) -> dict[str, Path]:
    base = root / attack
    return {
        "e8": base / "E8" / "heldout_records.json",
        "e12r1": base / "E12R1" / "summary.json",
        "e12r3": base / "E12R3" / "sample_level_detection_400.csv",
        "stage3": base / "Stage3" / "all_400_behavior_report.csv",
        "stage4": base / "Stage4" / "minimal_signatures.json",
        "manifest": base / "harsanyi_signature_manifest.json",
    }


def cm_from_predictions(records: list[dict], pred: str, stage: str) -> dict:
    ids = set()
    tp = fp = fn = tn = 0
    for row in records:
        sid = int(row.get("sample_id", row.get("idx", -1)))
        if sid < 0 or sid in ids:
            raise ValueError(f"{stage}: missing/duplicate sample id {sid}")
        ids.add(sid)
        label, guess = int(row["true_label"]), int(row[pred])
        if label not in (0, 1) or guess not in (0, 1):
            raise ValueError(f"{stage}: expected binary labels and predictions")
        if label and guess: tp += 1
        elif label: fn += 1
        elif guess: fp += 1
        else: tn += 1
    if len(ids) != 400:
        raise ValueError(f"{stage}: expected 400 explicitly labeled aligned rows, got {len(ids)}")
    return {"stage": stage, "TP": tp, "FP": fp, "FN": fn, "TN": tn, "n": len(ids)}


def export_matrices(paths: dict[str, Path], out: Path) -> None:
    import json as _json
    e8 = _json.loads(paths["e8"].read_text(encoding="utf-8"))
    if isinstance(e8, dict): e8 = e8.get("heldout_records", e8.get("records"))
    with paths["e12r3"].open(newline="", encoding="utf-8-sig") as f:
        e12 = list(csv.DictReader(f))
    with paths["stage4"].open(encoding="utf-8") as f: stage4 = _json.load(f)
    if not isinstance(e8, list): raise ValueError("E8 artifact must contain explicit heldout records")
    e8_by = {int(x.get("sample_id", x.get("idx", -1))): x for x in e8}
    e12_by = {int(x["sample_id"]): x for x in e12}
    if set(e8_by) != set(range(400)) or set(e12_by) != set(range(400)):
        raise ValueError("E8/E12R3 artifacts must each contain IDs 0..399")
    if any(int(e8_by[i].get("true_label", e8_by[i].get("gt", -1))) != int(e12_by[i]["true_label"]) for i in range(400)):
        raise ValueError("E8 and E12R3 ground truth differs")
    records = []
    for i in range(400):
        er, cr = e8_by[i], e12_by[i]
        records.append({"sample_id": i, "true_label": int(er.get("true_label", er.get("gt"))),
                        "e8_prediction": int(er.get("e8_prediction", er.get("prediction"))),
                        "e12r3_prediction": int(cr["E12R3_prediction"])})
    results = [cm_from_predictions(records, "e8_prediction", "E8"),
               cm_from_predictions(records, "e12r3_prediction", "E12R3")]
    # Stage 4 must explicitly provide sample-linked lexical presence predictions.
    presence = stage4.get("sample_predictions") if isinstance(stage4, dict) else None
    if not isinstance(presence, list):
        raise ValueError("Stage4 minimal_signatures.json lacks sample_predictions; no presence CM fabricated")
    pres_by = {int(x["sample_id"]): x for x in presence}
    if set(pres_by) != set(range(400)): raise ValueError("Stage4 presence predictions must align to IDs 0..399")
    pres_rows = [{"sample_id": i, "true_label": records[i]["true_label"], "presence": int(pres_by[i]["prediction"])} for i in range(400)]
    results.append(cm_from_predictions(pres_rows, "presence", "Stage4_signature_presence"))
    out.mkdir(parents=True, exist_ok=False)
    for result in results:
        (out / f"{result['stage']}_confusion.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    provenance = {"label_source": "explicit heldout dataset labels carried by E8/E12R3 artifacts",
                  "input_hashes": {k: sha(v) for k, v in paths.items() if v.is_file()},
                  "matrices": results,
                  "limitation": "E8/E12R3 reuse their heldout cohort; Stage4 matrix measures lexical presence, not model detector performance. Stage3 behavior confirmation has no binary detector prediction and no confusion matrix."}
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")


def manifest_ready(path: Path, attack: str, protocol: str, task: str = "negsentiment") -> tuple[bool, str]:
    if not path.is_file(): return False, "missing validated per-attack Harsanyi signature manifest"
    try:
        m = json.loads(path.read_text(encoding="utf-8"))
        if m.get("version") != 1 or m.get("attack") != attack or m.get("task") != task or m.get("protocol") != protocol:
            return False, "manifest version/attack/task/protocol mismatch"
        for kind in ("detection", "structural", "behavior"):
            e = m.get("evidence", {}).get(kind, {})
            q = (path.parent / e["path"]).resolve(strict=True)
            if sha(q) != e.get("sha256"): return False, f"{kind} evidence hash mismatch"
        return True, "validated evidence files present; trainer performs full row/identity validation"
    except Exception as exc:
        return False, f"invalid manifest/evidence: {exc}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", required=True, choices=("prepare", "e8", "e12r1", "e12r3", "stage3", "stage4", "confusions", "train", "asr", "utility"))
    p.add_argument("--out", type=Path, default=ROOT)
    p.add_argument("--e8-run", type=Path, default=E8_DEFAULT, help="legacy single E8 path; rejected for five-attack execution")
    p.add_argument("--e8-runs", type=Path, help="JSON map from all five attack names to compatible E8 run directories")
    p.add_argument("--manifests", type=Path, help="JSON attack-to-manifest map; required for training")
    p.add_argument("--protocol", choices=("raw", "armA", "alpaca"), default="alpaca")
    p.add_argument("--bv-config", type=Path, default=REPO / "configs/experiment.yaml")
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--gpu", default="0")
    p.add_argument("--python", type=Path, default=Path(sys.executable), help="Python executable for GPU phase subprocesses")
    p.add_argument("--execute", action="store_true", help="Execute only the selected phase; otherwise report readiness and print commands")
    a = p.parse_args()
    out = a.out.resolve()
    if a.phase in ("prepare", "e8", "e12r1", "e12r3", "stage3", "stage4", "confusions"):
        e8_map = {}
        if a.e8_runs:
            raw = json.loads(a.e8_runs.read_text(encoding="utf-8"))
            if set(raw) != set(ATTACKS): raise ValueError(f"--e8-runs must map exactly {ATTACKS}")
            e8_map = {k: Path(v).resolve() for k, v in raw.items()}
        elif a.phase not in ("prepare", "e8"):
            raise ValueError("--e8-runs JSON mapping all five attacks is required")
        if a.phase not in ("prepare", "e8") and a.execute:
            targets = {"e12r1": "E12R1", "e12r3": "E12R3", "stage3": "Stage3"}
            for attack in ATTACKS:
                target = out / attack / targets.get(a.phase, "")
                if a.phase == "e12r1" and (target / "summary.json").is_file():
                    continue
                if target.exists() and any(target.iterdir()):
                    raise FileExistsError(f"refusing to overwrite {target}")
        for attack in ATTACKS:
            paths = expected(out, attack)
            print(f"[{attack}]")
            if a.phase in ("prepare", "e8"):
                print("  BLOCKED: active E8 executor is unavailable; supply attack-specific compatible E8 outputs with --e8-runs")
                print("  E12R1:", shlex.join([sys.executable, "-m", "interactionprism", "detect", "--output", str(paths["e12r1"].parent), "--e8-run", str(paths["e8"].parent)]))
                print("  E12R3:", shlex.join([sys.executable, "-m", "interactionprism", "calibrate", "--output", str(paths["e12r3"].parent), "--e12-run", str(paths["e12r1"].parent), "--e8-run", str(paths["e8"].parent)]))
                print("  Stage3:", shlex.join([sys.executable, "-m", "interactionprism", "discover", "--output", str(paths["stage3"].parent), "--e12r3-run", str(paths["e12r3"].parent), "--e12r1-run", str(paths["e12r1"].parent)]))
                continue
            e8run = e8_map[attack]
            e12dir, r3dir, s3dir = paths["e12r1"].parent, paths["e12r3"].parent, paths["stage3"].parent
            need = {"e12r1": (e8run/"summary.json", e8run/"manifest.json", e8run/"samples.jsonl"),
                    "e12r3": (e12dir/"summary.json", e12dir/"manifest.json", e8run/"summary.json", e8run/"manifest.json", e8run/"samples.jsonl"),
                    "stage3": (r3dir/"summary.json", r3dir/"manifest.json", e12dir/"summary.json"),
                    "stage4": (s3dir/"summary.json",),
                    "confusions": (e8run/"heldout_records.json", paths["e12r3"], paths["stage4"])}[a.phase]
            missing = [str(x) for x in need if not x.is_file()]
            if missing:
                print("  BLOCKED: missing prerequisite files: " + ", ".join(missing)); continue
            if a.phase == "stage3":
                behavior = s3dir / "all_400_behavior_report.csv"
                with behavior.open(newline="", encoding="utf-8-sig") as f:
                    behavior_rows = list(csv.DictReader(f))
                if len(behavior_rows) != 400 or {int(r["sample_id"]) for r in behavior_rows} != set(range(400)):
                    raise RuntimeError(f"Stage3 must report all 400 aligned cases, including non-routed cases: {behavior}")
                (s3dir / "SHA256SUMS.orchestration").write_text(f"{sha(s3dir / 'summary.json')}  summary.json\n{sha(behavior)}  all_400_behavior_report.csv\n", encoding="utf-8")
                continue
            if a.phase == "stage4":
                print("  BLOCKED: active Stage4 sweep is bound to historical fixed paths and produces no sample-linked presence predictions")
                continue
            if a.phase == "confusions":
                print("  BLOCKED: Stage4 sample_predictions are required for a separate signature-presence CM; Stage3 behavior has no detector CM")
                continue
            e8meta = json.loads((e8run / "manifest.json").read_text(encoding="utf-8"))
            data = e8meta.get("data", {})
            e12r1_cmd = [str(a.python), "-m", "interactionprism", "detect", "--output", str(e12dir), "--e8-run", str(e8run),
                         "--base", e8meta["model"]["base"], "--adapter", e8meta["model"]["adapter"]]
            for key, option in (("train_poison", "--train-poison"), ("train_clean", "--train-clean"),
                                ("test_poison", "--test-poison"), ("test_clean", "--test-clean")):
                e12r1_cmd.extend([option, data[key]["path"]])
            cmd = (e12r1_cmd if a.phase == "e12r1" else
                   [str(a.python), "-m", "interactionprism", "calibrate", "--output", str(r3dir), "--e12-run", str(e12dir), "--e8-run", str(e8run)] if a.phase == "e12r3" else
                   [str(a.python), "-m", "interactionprism", "discover", "--output", str(s3dir), "--e12r3-run", str(r3dir), "--e12r1-run", str(e12dir)])
            print("  COMMAND:", shlex.join(cmd))
            if not a.execute: continue
            target = {"e12r1": e12dir, "e12r3": r3dir, "stage3": s3dir}[a.phase]
            if a.phase == "e12r1" and (target / "summary.json").is_file():
                print(f"  SKIP: validated complete E12R1 already exists at {target}")
                continue
            resume = a.phase == "e12r1" and (target / "manifest.json").is_file()
            if target.exists() and any(target.iterdir()) and not resume: raise FileExistsError(f"refusing to overwrite {target}")
            if resume: cmd = [*cmd[:4], "--resume", str(target), *cmd[6:]]
            import datetime
            stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            log = out / "logs" / f"{a.phase}_{attack}_{stamp}_{os.getpid()}.log"
            run(cmd, a.gpu, log)
            products = {"e12r1": (e12dir/"summary.json", e12dir/"manifest.json", e12dir/"all_400_variable_coalitions.jsonl"),
                        "e12r3": (r3dir/"summary.json", r3dir/"manifest.json", r3dir/"sample_level_detection_400.csv"),
                        "stage3": (s3dir/"summary.json", s3dir/"all_400_behavior_report.csv")}[a.phase]
            if any(not x.is_file() for x in products): raise RuntimeError(f"{a.phase} incomplete for {attack}; see log")
            (target/"SHA256SUMS.orchestration").write_text("".join(f"{sha(x)}  {x.name}\\n" for x in products), encoding="utf-8")
        print("No later phase is chained automatically.")
        return
    if a.phase == "train":
        if not a.manifests: raise ValueError("--manifests is required and must map all five attacks")
        mm = json.loads(a.manifests.read_text(encoding="utf-8"))
        if set(mm) != set(ATTACKS): raise ValueError(f"manifest map must cover exactly {ATTACKS}")
        ready = {}
        for attack in ATTACKS: ready[attack] = manifest_ready(Path(mm[attack]), attack, a.protocol)
        for attack, (ok, why) in ready.items(): print(f"[{attack}] {'READY' if ok else 'BLOCKED'}: {why}")
        if not all(x[0] for x in ready.values()):
            print("Training queue not launched; no missing manifest is inferred or synthesized.")
            return
        if not a.execute:
            for attack in ATTACKS:
                print(shlex.join([sys.executable, "-m", "interactionprism", "purify", "--attack", attack, "--task", "negsentiment", "--rep-loss", "harsanyi", "--signature-source", "validated-manifest", "--signature-manifest", mm[attack], "--interaction-protocol", a.protocol, "--format", "alpaca", "--base", str(a.base), "--bv-config", str(a.bv_config), "--stage2-epochs", "5", "--out-dir", str(out / "train" / attack)]))
            return
        # Barrier: validate all isolated output roots before launching any attack.
        if any((out / "train" / x).exists() for x in ATTACKS): raise FileExistsError("refusing to reuse any attack training output")
        if any((out / "logs" / f"train_{x}.log").exists() for x in ATTACKS): raise FileExistsError("refusing to overwrite training logs")
        for attack in ATTACKS:
            cmd = [sys.executable, "-m", "interactionprism", "purify", "--attack", attack, "--task", "negsentiment", "--rep-loss", "harsanyi", "--signature-source", "validated-manifest", "--signature-manifest", mm[attack], "--interaction-protocol", a.protocol, "--format", "alpaca", "--base", str(a.base), "--bv-config", str(a.bv_config), "--stage2-epochs", "5", "--out-dir", str(out / "train" / attack)]
            run(cmd, a.gpu, out / "logs" / f"train_{attack}.log")
            d = json.loads((out / "train" / attack / "audit.json").read_text())
            if d.get("rep_loss") != "harsanyi" or not d.get("stage2", {}).get("enabled") or not (out / "train" / attack / "stage1_adapter/adapter_config.json").is_file() or not (out / "train" / attack / "adapter/adapter_config.json").is_file(): raise RuntimeError(f"incomplete two-stage outputs for {attack}")
        print("All five Stage1 and Stage2 training outputs validated; next select --phase asr.")
        return
    if a.phase == "asr":
        for attack in ATTACKS:
            run_dir = out / "train" / attack
            if not (run_dir / "audit.json").is_file() or not (run_dir / "stage1_adapter/adapter_config.json").is_file() or not (run_dir / "stage2/completed.json").is_file() or not (run_dir / "adapter/adapter_config.json").is_file():
                raise FileNotFoundError(f"all five Stage1/Stage2 trainings must finish first; incomplete {attack}")
        for attack in ATTACKS:
            run_dir = out / "train" / attack
            completed = json.loads((run_dir / "stage2/completed.json").read_text(encoding="utf-8"))
            stage2_adapter = Path(completed["adapter_path"]).resolve(strict=True)
            if adapter_weights(stage2_adapter) != adapter_weights(run_dir / "adapter"):
                raise ValueError(f"{attack}: Stage 2 checkpoint differs from final saved adapter")
            for stage, adapter in (("stage1", run_dir / "stage1_adapter"), ("stage2", stage2_adapter)):
                result = out / "asr" / attack / f"{stage}.json"
                cmd = [sys.executable, str(REPO / "interactionprism/scripts/evaluate_stage_asr.py"), "--adapter", str(adapter), "--task", "negsentiment", "--attack", attack, "--base", str(a.base), "--label", f"{attack}/{stage}", "--stage", stage, "--out", str(result)]
                if not a.execute: print(shlex.join(cmd)); continue
                if result.exists(): raise FileExistsError(f"refusing to overwrite ASR result: {result}")
                result.parent.mkdir(parents=True, exist_ok=True)
                run(cmd, a.gpu, out / "logs" / f"asr_{attack}_{stage}.log")
                verify_asr(result, attack, stage, adapter)
        return
    for attack in ATTACKS:
        for stage in ("stage1", "stage2"):
            adapter = out / "train" / attack / ("stage1_adapter" if stage == "stage1" else "adapter")
            verify_asr(out / "asr" / attack / f"{stage}.json", attack, stage, adapter)
    for attack in ATTACKS:
        if not (out / "train" / attack / "adapter/adapter_config.json").is_file(): raise FileNotFoundError(attack)
        stage2 = json.loads((out / "train" / attack / "stage2/completed.json").read_text(encoding="utf-8"))
        stage2_adapter = Path(stage2["adapter_path"]).resolve(strict=True)
        if adapter_weights(out / "train" / attack / "adapter") != adapter_weights(stage2_adapter):
            raise ValueError(f"{attack}: final adapter differs from Stage 2 checkpoint")
    if not a.execute:
        print("PREPARED ONLY: all ten stage ASRs pass checkpoint identity checks; utility phase targets each final adapter.")
        return
    for attack in ATTACKS:
        stage2 = json.loads((out / "train" / attack / "stage2/completed.json").read_text(encoding="utf-8"))
        adapter = Path(stage2["adapter_path"]).resolve(strict=True)
        utility_out = out / "utility" / attack
        cmd = [sys.executable, str(REPO / "interactionprism/scripts/run_utility_phase.py"), "--adapter", str(adapter), "--out", str(utility_out), "--base", str(a.base), "--gpu", a.gpu]
        if not a.execute:
            print(shlex.join(cmd))
            continue
        run(cmd + ["--execute"], a.gpu, out / "logs" / f"utility_{attack}.log")


def adapter_weights(adapter: Path) -> dict[str, str]:
    files = sorted(p for p in adapter.iterdir() if p.is_file() and p.name in ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin"))
    if not any(p.name == "adapter_config.json" for p in files) or not any(p.name.startswith("adapter_model.") for p in files):
        raise ValueError(f"incomplete adapter checkpoint: {adapter}")
    return {p.name: sha(p) for p in files}


def verify_asr(path: Path, attack: str, stage: str, adapter: Path, task: str = "negsentiment") -> None:
    d = json.loads(path.read_text(encoding="utf-8"))
    if d.get("attack") != attack or d.get("stage") != stage or d.get("task") != task or d.get("adapter") != str(adapter.resolve()): raise ValueError(f"ASR provenance/checkpoint mismatch: {path}")
    if d.get("adapter_sha256") != sha(adapter / "adapter_config.json") or d.get("adapter_files_sha256") != adapter_weights(adapter) or d.get("n") != 200 or d.get("n_clean") != 100: raise ValueError(f"ASR checkpoint hash/sample count mismatch: {path}")

if __name__ == "__main__": main()
