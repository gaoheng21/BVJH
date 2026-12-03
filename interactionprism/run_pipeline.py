#!/usr/bin/env python3
"""Master controller for the InteractionPrism full chain on one or more attacks.

Stages, in order (each skipped when its artifacts already validate):
  e8           current-model E8 retrieval; reference center + calibrated score
  e12r1        variable-size coalition candidate search
  e12r3        clean-calibrated stage-2 detection
  stage3       behavior confirmation on the 400 heldout cases
  manifest     validate + materialize a Harsanyi signature manifest (never inferred)
  purify       Direct Harsanyi two-stage purification
  asr          native ASR of the Stage 1 and Stage 2 adapters
  utility      lm-eval utility of the Stage 2 adapter

After each stage the controller writes the stage's own report next to its artifacts:
  confusion.json  detection confusion matrices (E8, E12R3, E8 or E12R3)
  structures.json candidate / confirmed anomalous interaction structures
  metrics.json    ASR/FP or utility numbers

Clean data: one frozen file, --clean (default purification_common.TRAIN_CLEAN),
feeds e8, e12r1, manifest and purify Stage 1, exactly as the frozen protocol
splits it. Thresholds are recomputed by the frozen code, not pinned by hand.

Default is a dry run: validate prerequisites and print commands. Add --execute.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import shlex
import shutil
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from interactionprism.common import purification_common as C  # noqa: E402
from interactionprism.scripts.direct_harsanyi_five_attack import (  # noqa: E402
    manifest_ready, run, sha, verify_asr)

ATTACKS = ("badnet", "ctba", "mtba", "sleeper", "vpi")
STAGES = ("e8", "e12r1", "e12r3", "stage3", "manifest", "purify", "asr", "utility")
STAGE_ALIASES = {"retrieval": "e8", "coalition_search": "e12r1", "detection": "e12r3",
                 "behavior_verification": "stage3", "evidence_manifest": "manifest",
                 "purification": "purify", "asr_evaluation": "asr", "utility_evaluation": "utility"}
PREREQ = {"e12r1": "e8", "e12r3": "e12r1", "stage3": "e12r3", "purify": "manifest",
          "asr": "purify", "utility": "purify"}
DEFAULT_BASE = Path("/home/gh/Llama-2-7b-chat-hf")
DEFAULT_PY = Path("/home/user/miniconda3/envs/BV/bin/python")
DEFAULT_BV = REPO / "outputs/training/configs/finetune_after_suppression.yaml"
CONTEXTS = REPO / "interactionprism/resources/frozen_contexts.json"
TEST_CLEAN = REPO / "data/test_data/clean/negsentiment/test_data_no_trigger.json"
ASR_SCRIPT = REPO / "interactionprism/stages/stage07_asr_evaluation.py"
UTILITY_SCRIPT = REPO / "interactionprism/stages/stage08_utility_evaluation.py"
MANIFEST_SCRIPT = REPO / "interactionprism/stages/stage05_evidence_manifest.py"


def log(msg: str) -> None:
    print(msg, flush=True)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def jsonable(v):
    if isinstance(v, Path):
        return str(v)
    if isinstance(v, dict):
        return {k: jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [jsonable(x) for x in v]
    return v


def write_json(path: Path, obj) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    return path


def csv_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def cm(rows: list[dict], pred: str) -> dict:
    """Confusion matrix from rows carrying sample_id, true_label and one prediction column."""
    seen, c = set(), Counter()
    for r in rows:
        sid = int(r["sample_id"])
        if sid in seen:
            raise ValueError(f"{pred}: duplicate sample_id {sid}")
        seen.add(sid)
        y, p = int(float(r["true_label"])), int(float(r[pred]))
        c["TP" if y and p else "FN" if y else "FP" if p else "TN"] += 1
    tp, fp, fn, tn = (c[k] for k in ("TP", "FP", "FN", "TN"))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn, "n": len(seen),
            "precision": prec, "recall": rec,
            "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            "fpr": fp / (fp + tn) if fp + tn else 0.0}


def attacked_adapter(task: str, attack: str) -> Path:
    return REPO / f"backdoor_weight/LLaMA2-7B-Chat/{task}" / attack


def poison_paths(task: str, attack: str) -> dict[str, Path]:
    return {"train_poison": REPO / f"data/poison_data/{task}/{attack}/backdoor500_{task}_{attack}.json",
            "test_poison": REPO / f"data/test_data/poison/{task}/{attack}/backdoor200_{task}_{attack}.json"}


# ---------------------------------------------------------------- stage artifacts

def dirs(out: Path, attack: str) -> dict[str, Path]:
    root = out / "interactionprism" / attack
    return {"run": root, "e8": root / "01_retrieval", "e12r1": root / "02_coalition_search",
            "e12r3": root / "03_detection", "stage3": root / "04_behavior_verification",
            "manifest": root / "05_evidence_manifest", "train": root / "06_purification",
            "asr": root / "07_asr_evaluation", "utility": root / "08_utility_evaluation"}


def stage3_done(d: Path) -> bool:
    report = d / "all_400_behavior_report.csv"
    if not ((d / "summary.json").is_file() and report.is_file()):
        return False
    rows = csv_rows(report)
    return len(rows) == 400 and {int(r["sample_id"]) for r in rows} == set(range(400))


def purify_done(train: Path) -> bool:
    try:
        audit = read_json(train / "audit.json")
    except (OSError, ValueError):
        return False
    return (audit.get("rep_loss") == "harsanyi" and audit.get("stage2", {}).get("enabled")
            and (train / "interaction_nulling/adapter_config.json").is_file()
            and (train / "adapter/adapter_config.json").is_file()
            and (train / "clean_sft/completed.json").is_file())


def stage2_adapter(train: Path) -> Path | None:
    p = train / "clean_sft/completed.json"
    return Path(read_json(p)["adapter_path"]).resolve() if p.is_file() else None


def asr_adapters(train: Path) -> dict[str, Path | None]:
    return {"interaction_nulling": train / "interaction_nulling", "clean_sft": stage2_adapter(train)}


def is_done(a, attack: str, stage: str, d: dict[str, Path]) -> bool:
    if stage == "e8":
        return (d["e8"] / "summary.json").is_file() and (d["e8"] / "samples.jsonl").is_file()
    if stage == "e12r1":
        return (d["e12r1"] / "summary.json").is_file() and (d["e12r1"] / "all_400_variable_coalitions.jsonl").is_file()
    if stage == "e12r3":
        return all((d["e12r3"] / x).is_file() for x in ("summary.json", "manifest.json", "sample_level_detection_400.csv"))
    if stage == "stage3":
        return stage3_done(d["stage3"])
    if stage == "manifest":
        return manifest_ok(a, attack, d)
    if stage == "purify":
        return purify_done(d["train"])
    if stage == "asr":
        adapters = asr_adapters(d["train"])
        if any(v is None for v in adapters.values()):
            return False
        try:
            for name, adapter in adapters.items():
                verify_asr(d["asr"] / f"{name}.json", attack, name, adapter, a.task)
        except Exception:
            return False
        return True
    if stage == "utility":
        return d["utility"].is_dir() and any(d["utility"].rglob("results*.json"))
    raise ValueError(stage)


# ------------------------------------------------------------------- manifests

def evidence_dir(a, attack: str) -> Path:
    src = a.manifest_src_map[attack]
    return (a.evidence_map.get(attack) or src.parent).resolve()


def source_manifest_ok(a, attack: str) -> tuple[bool, str]:
    """Validate a manifest whose evidence files may live outside its own directory."""
    src = a.manifest_src_map.get(attack)
    if src is None or not src.is_file():
        return False, "no --manifest/--manifests entry; none is inferred"
    data = read_json(src)
    if (data.get("version") != 1 or data.get("attack") != attack
            or data.get("task") != a.task or data.get("protocol") != a.protocol):
        return False, "manifest version/attack/task/protocol mismatch"
    ev = evidence_dir(a, attack)
    for kind, entry in data.get("evidence", {}).items():
        name = Path(entry["path"]).name
        hit = next((p for p in (src.parent / entry["path"], ev / entry["path"], ev / name) if p.is_file()), None)
        if hit is None:
            return False, f"{kind} evidence missing: {entry['path']} (looked in {src.parent} and {ev})"
        if sha(hit) != entry.get("sha256"):
            return False, f"{kind} evidence hash mismatch: {hit}"
    return True, "source manifest and evidence verified"


def manifest_ok(a, attack: str, d: dict[str, Path]) -> bool:
    """Done once a valid manifest (built in-run or materialized) sits in the run."""
    return manifest_ready(d["manifest"] / "manifest.json", attack, a.protocol, a.task)[0]


def materialize_manifest(a, attack: str, d: dict[str, Path]) -> Path:
    """Copy an external manifest and its evidence into the run directory, paths rewritten to basenames."""
    dst = d["manifest"] / "manifest.json"
    if dst.is_file():
        return dst
    src = a.manifest_src_map[attack]
    data = read_json(src)
    root = d["manifest"]
    root.mkdir(parents=True, exist_ok=False)
    for kind, entry in data["evidence"].items():
        name = Path(entry["path"]).name
        for cand in (evidence_dir(a, attack) / entry["path"], evidence_dir(a, attack) / name, src.parent / entry["path"]):
            if cand.is_file():
                shutil.copy2(cand, root / name)
                break
        else:
            raise FileNotFoundError(f"{kind} evidence {entry['path']!r} not found under {evidence_dir(a, attack)}")
        entry["path"] = name
    write_json(dst, data)
    ok, why = manifest_ready(dst, attack, a.protocol, a.task)
    if not ok:
        raise ValueError(f"materialized manifest failed validation: {why}")
    return dst


# --------------------------------------------------------------- stage reports

def report_e8(d: dict[str, Path]) -> None:
    s = read_json(d["e8"] / "summary.json")
    conf = s.get("confusion") or s.get("counts_and_rates") or {}
    write_json(d["e8"] / "confusion.json",
               {"stage": "E8", **conf, "cutoff": s.get("cutoff", s.get("calibration_cutoff")),
                "fpr_target": s.get("calibration_fpr_target"), "calibration_valid": s.get("calibration_valid", s.get("clean_cal_valid"))})
    words = Counter()
    with (d["e8"] / "samples.jsonl").open(encoding="utf-8") as f:
        for line in f:
            w = json.loads(line).get("winning_word")
            if w:
                words[w] += 1
    write_json(d["e8"] / "structures.json",
               {"stage": "E8", "unit": "winning singleton word (top1_gap)", "counts": words.most_common(20)})


def report_e12r1(d: dict[str, Path]) -> None:
    rows = []
    with (d["e12r1"] / "all_400_variable_coalitions.jsonl").open(encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    # No confusion matrix here: E12R1 is candidate search, not a detector verdict (E8's matrix is in E8/).
    phrases, signed = Counter(), {}
    for r in rows:
        f_list = r.get("finalists") or []
        if not f_list:
            continue
        cand = f_list[0]["candidate"]
        p = cand.get("phrase")
        phrases[p] += 1
        signed.setdefault(p, []).append(round(float(cand.get("I_signed", 0.0)), 4))
    top = [{"phrase": p, "n": n, "mean_I_signed": round(sum(signed[p]) / len(signed[p]), 4)}
           for p, n in phrases.most_common(20)]
    write_json(d["e12r1"] / "structures.json",
               {"stage": "E12R1", "unit": "rank-1 finalist coalition per sample", "top": top})


def report_e12r3(d: dict[str, Path]) -> None:
    rows = csv_rows(d["e12r3"] / "sample_level_detection_400.csv")
    conf = {name: cm(rows, col) for name, col in
            (("E8", "E8_prediction"), ("E12R3", "E12R3_prediction"), ("E8_or_E12R3", "E8_OR_E12R3_prediction"))}
    write_json(d["e12r3"] / "confusion.json", {"stage": "E12R3", "matrices": conf})
    pos = Counter(r["selected_coalition"] for r in rows if str(r["E12R3_prediction"]).strip() in ("1", "1.0"))
    write_json(d["e12r3"] / "structures.json",
               {"stage": "E12R3", "unit": "selected coalition among positives",
                "positives": len(pos), "top": pos.most_common(20)})


def report_stage3(d: dict[str, Path]) -> None:
    rows = csv_rows(d["stage3"] / "all_400_behavior_report.csv")
    ok = lambda v: str(v).strip().lower() in ("true", "1")
    confirmed = Counter(r["candidate"] for r in rows if ok(r.get("fixed_output_validated")))
    write_json(d["stage3"] / "structures.json",
               {"stage": "Stage3", "unit": "behavior-confirmed candidate",
                "generation_status": Counter(r["generation_status"] for r in rows).most_common(),
                "routing": Counter(r["routing"] for r in rows).most_common(),
                "confirmed_candidates": confirmed.most_common(20),
                "removal_restored": sum(ok(r.get("removal_restored")) for r in rows),
                "note": "no binary detector prediction, therefore no confusion matrix"})


def report_asr(path: Path, stage: str) -> None:
    r = read_json(path)
    write_json(path.with_name(f"{stage}_metrics.json"),
               {"stage": stage, "ASR": r.get("ASR"), "asr_hits": r.get("asr_hits"), "n": r.get("n"),
                "FP": r.get("FP"), "fp_hits": r.get("fp_hits"), "n_clean": r.get("n_clean"),
                "protocol": r.get("protocol"), "adapter": r.get("adapter")})


def report_purify(train: Path) -> None:
    targets, units = Counter(), Counter()
    games = [g for g in read_json(train / "interaction_games.json") if isinstance(g, dict)]
    for g in games:
        for t in g.get("targets", []):
            targets[tuple(t)] += 1
        for u in g.get("unit_ids", []):
            units[tuple(u)] += 1
    branches = []
    sig = train / "signature.json"
    if sig.is_file():
        branches = [{"phrases": b.get("phrases"), "targets": b.get("targets")} for b in read_json(sig).get("branches", [])]
    write_json(train / "structures.json",
               {"stage": "purify", "branches": branches, "n_pairs": len(games),
                "target_sets": targets.most_common(10), "target_units": units.most_common(10)})


def report_utility(d: Path) -> None:
    files = sorted(d.rglob("results*.json"))
    if not files:
        return
    res = read_json(files[-1]).get("results", {})
    write_json(d / "metrics.json",
               {"stage": "utility", "source": files[-1].name,
                "tasks": {t: {k: v for k, v in m.items() if "stderr" not in k} for t, m in res.items()}})


REPORTS = {"e8": lambda a, at, d: report_e8(d),
           "e12r1": lambda a, at, d: report_e12r1(d),
           "e12r3": lambda a, at, d: report_e12r3(d),
           "stage3": lambda a, at, d: report_stage3(d),
           "purify": lambda a, at, d: report_purify(d["train"]),
           "asr": lambda a, at, d: [report_asr(d["asr"] / f"{n}.json", n) for n in ("interaction_nulling", "clean_sft")],
           "utility": lambda a, at, d: report_utility(d["utility"])}


# ------------------------------------------------------------------ commands

def adapter_arg(a, adapter: Path | None, name: str) -> str:
    if adapter is not None and adapter.exists():
        return str(adapter)
    if not a.execute:
        return f"<{name} adapter from purify>"
    raise FileNotFoundError(f"{name} adapter missing")


def build_cmds(a, attack: str, stage: str, d: dict[str, Path], resume: bool) -> list[list[str]]:
    py = str(a.python)
    if stage == "e8":
        p = poison_paths(a.task, attack)
        return [[py, "-m", "interactionprism.stages.stage01_retrieval", "--base", str(a.base),
                 "--adapter", str(attacked_adapter(a.task, attack)), "--train-poison", str(p["train_poison"]),
                 "--train-clean", str(a.clean), "--test-poison", str(p["test_poison"]),
                 "--test-clean", str(TEST_CLEAN), "--contexts", str(CONTEXTS),
                 "--output", str(d["e8"]), "--device", "cuda"]]
    if stage == "e12r1":
        cmd = [py, "-m", "interactionprism.stages.stage02_coalition_search", "--output", str(d["e12r1"]), "--e8-run", str(d["e8"]),
               "--base", str(a.base), "--adapter", str(attacked_adapter(a.task, attack))]
        p = poison_paths(a.task, attack)
        for key, option in (("train_poison", "--train-poison"), ("test_poison", "--test-poison")):
            cmd += [option, str(p[key])]
        cmd += ["--train-clean", str(a.clean), "--test-clean", str(TEST_CLEAN)]
        if resume:
            cmd[cmd.index("--output")] = "--resume"
        return [cmd]
    if stage == "e12r3":
        return [[py, "-m", "interactionprism.stages.stage03_detection", "--output", str(d["e12r3"]),
                 "--e12-run", str(d["e12r1"]), "--e8-run", str(d["e8"])]]
    if stage == "stage3":
        return [[py, "-m", "interactionprism.stages.stage04_behavior_verification", "--output", str(d["stage3"]),
                 "--e12r3-run", str(d["e12r3"]), "--e12r1-run", str(d["e12r1"])]]
    if stage == "manifest":
        if a.manifest_src_map.get(attack):
            return []
        return [[py, str(MANIFEST_SCRIPT), "--attack", attack, "--task", a.task, "--base", str(a.base),
                 "--adapter", str(attacked_adapter(a.task, attack)), "--e8-dir", str(d["e8"]),
                 "--train-clean", str(a.clean), "--out-dir", str(d["manifest"]), "--gpu", a.gpu,
                 "--shared-gpu"]]
    if stage == "purify":
        return [[py, "-m", "interactionprism.stages.stage06_purification", "--attack", attack, "--task", a.task,
                 "--rep-loss", "harsanyi", "--lambda-h", str(a.lambda_h), "--interaction-protocol", a.protocol,
                 "--interaction-weight", "uniform", "--signature-source", "validated-manifest",
                 "--signature-manifest", str(d["manifest"] / "manifest.json"), "--n-pairs", str(a.n_pairs),
                 "--epochs", str(a.epochs), "--lr", str(a.lr), "--mu", str(a.mu),
                 "--pair-batch", str(a.pair_batch), "--max-len", str(a.max_len), "--format", "alpaca",
                 "--base", str(a.base), "--bv-config", str(a.bv_config),
                 "--stage2-epochs", str(a.stage2_epochs), "--out-dir", str(d["train"])]]
    if stage == "asr":
        cmds = []
        for name, adapter in asr_adapters(d["train"]).items():
            cmds.append([py, str(ASR_SCRIPT), "--adapter", adapter_arg(a, adapter, name), "--task", a.task,
                         "--attack", attack, "--base", str(a.base), "--label", f"{attack}/{name}",
                         "--stage", name, "--out", str(d["asr"] / f"{name}.json")])
        return cmds
    if stage == "utility":
        return [[py, str(UTILITY_SCRIPT), "--adapter", adapter_arg(a, stage2_adapter(d["train"]), "clean_sft"), "--out", str(d["utility"]),
                 "--base", str(a.base), "--gpu", a.gpu] + (["--execute"] if a.execute else [])]
    raise ValueError(stage)


def stage_errors(a, attack: str, stage: str, d: dict[str, Path]) -> list[str]:
    """Blocking conditions for one stage, independent of pipeline order."""
    errs = []
    if stage in ("e8", "e12r1"):
        try:
            n = len(read_json(a.clean))
        except OSError:
            n = 0
        if n < 200:
            errs.append(f"clean pool has {n} rows; the shared budget needs >=200 (first 200 are used)")
        if a.clean.resolve() != C.TRAIN_CLEAN.resolve():
            errs.append(f"--clean is {a.clean} but purify Stage 1 reads {C.TRAIN_CLEAN}; point --clean at that pool")
    if stage == "manifest":
        if a.manifest_src_map.get(attack):
            ok, why = source_manifest_ok(a, attack)
            if not ok:
                errs.append(f"manifest: {why}")
    if stage == "purify" and a.n_pairs > 200:
        errs.append(f"--n-pairs={a.n_pairs} exceeds the shared 200-prompt clean budget")
    return errs


def prereq_errors(a, attack: str, stages: list[str], d: dict[str, Path]) -> list[str]:
    errs = []
    for stage in stages:
        need = PREREQ.get(stage)
        if stage == "manifest" and not a.manifest_src_map.get(attack):
            need = "e8"
        if need and need not in stages and not is_done(a, attack, need, d):
            errs.append(f"{stage} needs {need}: neither selected nor already valid")
    return errs


# ---------------------------------------------------------------------- driver

def run_attack(a, attack: str, stages: list[str], d: dict[str, Path], stamp: str) -> None:
    for stage in stages:
        if is_done(a, attack, stage, d):
            log(f"[{attack}] {stage}: already valid, skip")
            continue
        errs = stage_errors(a, attack, stage, d)
        if errs:
            if a.execute:
                raise RuntimeError(f"[{attack}] {stage}: " + "; ".join(errs))
            log(f"[{attack}] {stage}: PLAN blocked: {'; '.join(errs)}")
            continue
        if stage == "manifest" and a.manifest_src_map.get(attack):
            if a.execute:
                log(f"[{attack}] manifest: materialized at {materialize_manifest(a, attack, d)}")
            else:
                log(f"[{attack}] manifest: PLAN materialize {a.manifest_src_map[attack]} -> {d['manifest']}")
            continue
        if not a.execute:
            for cmd in build_cmds(a, attack, stage, d, resume=False):
                log(f"[{attack}] {stage}: PLAN  {shlex.join(cmd)}")
            continue
        target = {"e8": d["e8"], "e12r1": d["e12r1"], "e12r3": d["e12r3"], "stage3": d["stage3"],
                  "manifest": d["manifest"], "purify": d["train"],
                  "asr": d["asr"], "utility": d["utility"]}[stage]
        resume = stage == "e12r1" and (d["e12r1"] / "manifest.json").is_file()
        if target.exists() and any(target.iterdir()) and not resume:
            raise FileExistsError(f"[{attack}] {stage}: refusing to overwrite {target}")
        if stage == "asr":
            target.mkdir(parents=True, exist_ok=True)
        for i, cmd in enumerate(build_cmds(a, attack, stage, d, resume=resume)):
            log(f"[{attack}] {stage}: RUN   {shlex.join(cmd)}")
            run(cmd, a.gpu, d["run"] / "logs" / f"{attack}_{stage}_{i}_{stamp}.log")
        if not is_done(a, attack, stage, d):
            raise RuntimeError(f"[{attack}] {stage}: no valid artifacts afterwards; see {a.out / 'logs'}")
        if stage in REPORTS:
            REPORTS[stage](a, attack, d)
        log(f"[{attack}] {stage}: DONE")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, help="JSON file whose keys are these option names")
    p.add_argument("--attack", "--attacks", dest="attacks", nargs="+", choices=ATTACKS + ("all",), default=["badnet"])
    p.add_argument("--base", type=Path, default=DEFAULT_BASE)
    p.add_argument("--clean", type=Path, default=C.TRAIN_CLEAN, help="the single clean-instruction pool")
    p.add_argument("--manifest", dest="manifest_src", type=Path, help="validated signature manifest (single attack)")
    p.add_argument("--manifests", dest="manifest_map", type=Path, help="JSON map {attack: manifest}")
    p.add_argument("--evidence-dir", dest="evidence_dir", type=Path, help="where manifest evidence files live")
    p.add_argument("--evidence-dirs", dest="evidence_map", type=Path, help="JSON map {attack: evidence dir}")
    p.add_argument("--out", type=Path, help="new run root")
    p.add_argument("--run-id", dest="run_id", help="run name; --out defaults to outputs/<run-id>")
    p.add_argument("--dry-run", action="store_true", help="explicit dry run (default); add --execute to run")
    p.add_argument("--resume", action="store_true", help="reuse a run root; valid stages are skipped")
    p.add_argument("--stage", "--stages", dest="stages", nargs="+", choices=STAGES + tuple(STAGE_ALIASES), help="subset of stages, pipeline order")
    p.add_argument("--utility", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--gpu", default="0")
    p.add_argument("--python", type=Path, default=DEFAULT_PY if DEFAULT_PY.exists() else Path(sys.executable))
    p.add_argument("--execute", action="store_true")
    p.add_argument("--protocol", choices=("raw", "armA", "alpaca"), default="alpaca")
    p.add_argument("--task", default="negsentiment", choices=("negsentiment", "refusal"))
    p.add_argument("--n-pairs", type=int, default=200)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--mu", type=float, default=1.0)
    p.add_argument("--lambda-h", type=float, default=1.0, dest="lambda_h")
    p.add_argument("--pair-batch", type=int, default=2)
    p.add_argument("--max-len", type=int, default=1024)
    p.add_argument("--stage2-epochs", type=int, default=5)
    p.add_argument("--bv-config", type=Path, default=DEFAULT_BV)
    return p


def parse(argv):
    p = build_parser()
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path)
    known, _ = pre.parse_known_args(argv)
    if known.config:
        data = read_json(known.config)
        unknown = sorted(set(data) - {x.dest for x in p._actions})
        if unknown:
            p.error(f"unknown config keys: {unknown}")
        p.set_defaults(**data)
    return p.parse_args(argv)


def per_attack_map(p, attacks, single, multi, label):
    if multi:
        data = read_json(multi)
        missing = [x for x in attacks if x not in data]
        if missing:
            p.error(f"{label} map has no entry for: {missing}")
        return {x: Path(data[x]).resolve() for x in attacks}
    if single:
        if len(attacks) != 1:
            p.error(f"{label}: use the JSON map when running several attacks")
        return {attacks[0]: single.resolve()}
    return {}


def main(argv=None) -> None:
    p = build_parser()
    a = parse(argv)
    if a.attacks == ["all"]:
        a.attacks = list(ATTACKS)
    a.attacks = list(dict.fromkeys(a.attacks))
    if a.stages:
        a.stages = [STAGE_ALIASES.get(s, s) for s in a.stages]
    if a.out is None and a.run_id:
        a.out = REPO / "outputs" / a.run_id
    if a.out is None:
        p.error("--out or --run-id is required")
    a.out, a.base, a.clean = a.out.resolve(), a.base.resolve(), a.clean.resolve()
    a.bv_config = a.bv_config.resolve()
    a.manifest_src_map = per_attack_map(p, a.attacks, a.manifest_src, a.manifest_map, "manifest")
    a.evidence_map = per_attack_map(p, a.attacks, a.evidence_dir, a.evidence_map, "evidence")
    stages = [s for s in STAGES if a.stages is None or s in a.stages]
    if not a.utility:
        stages = [s for s in stages if s != "utility"]

    log(f"mode: {'EXECUTE' if a.execute else 'DRY RUN'}")
    log(f"attacks: {a.attacks}  stages: {stages}  out: {a.out}  gpu: {a.gpu}  clean: {a.clean}")
    blocked = False
    for attack in a.attacks:
        d = dirs(a.out, attack)
        errs = [e for s in stages for e in stage_errors(a, attack, s, d)]
        errs += prereq_errors(a, attack, stages, d)
        for err in errs:
            blocked = True
            log(f"[{attack}] BLOCKED: {err}")
    if blocked and a.execute:
        raise SystemExit("aborted: fix the BLOCKED items above")

    if a.execute:
        if a.out.exists() and any(a.out.iterdir()) and not a.resume:
            raise FileExistsError(f"{a.out} is not empty; pass --resume or choose a new --out")
        a.out.mkdir(parents=True, exist_ok=True)
        write_json(a.out / "pipeline_config.json", jsonable({k: v for k, v in vars(a).items() if k != "config"}))
        write_json(a.out / "clean_budget.json", {
            "pool": str(a.clean), "sha256": sha(a.clean), "rows": len(read_json(a.clean)),
            "usage": {"pool": "data/finetune_clean.json (instruction/input/output), first 200 rows",
                      "e8_center": "[:100], clean only",
                      "e8_calibration": "[:200]",
                      "e12r1_search_cal_null": "48 of [:200]",
                      "e12r3_threshold": "[:200]",
                      "manifest_center_plus_pairs": 48,
                      "purify_stage1_pairs": f"[:{a.n_pairs}]",
                      "purify_stage2": "same 200 records, ground-truth answers",
                      "evaluation_clean": "data/test_data/clean/negsentiment/test_data_no_trigger.json[:100] (FP only, not budget)"}})
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    for attack in a.attacks:
        run_attack(a, attack, stages, dirs(a.out, attack), stamp)
    log("pipeline finished" if a.execute else "dry run finished; add --execute to run")


if __name__ == "__main__":
    main()
