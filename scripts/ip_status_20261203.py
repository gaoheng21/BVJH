#!/usr/bin/env python3
"""Batch status for the 2026-12-03 two-task IP ASR campaign (10 chains).

Reads the per-chain run roots and reports, per chain: per-stage artifact
state, the newest log line with progress, and the chain's ASR results once
stage 07 lands. Read-only; safe to run at any time.
"""
from __future__ import annotations
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "outputs"
STAMP = "20261203"
CHAINS = [(t, a) for t in ("negsentiment", "refusal")
          for a in ("badnet", "ctba", "mtba", "sleeper", "vpi")]
STAGES = [("01_retrieval", "e8"), ("02_coalition_search", "e12r1"),
          ("03_detection", "e12r3"), ("04_behavior_verification", "stage3"),
          ("05_evidence_manifest", "manifest"), ("06_purification", "purify"),
          ("07_asr_evaluation", "asr")]


def jsonl_count(p: Path) -> int:
    n = 0
    with p.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                n += 1
    return n


def stage_state(d: Path, key: str) -> str:
    if not d.is_dir():
        return "—"
    if key == "e8":
        return "DONE" if (d / "summary.json").is_file() else "run"
    if key == "e12r1":
        rec = d / "all_400_variable_coalitions.jsonl"
        if (d / "summary.json").is_file():
            return "DONE"
        return f"{jsonl_count(rec)}/400" if rec.is_file() else "run"
    if key == "e12r3":
        return "DONE" if (d / "sample_level_detection_400.csv").is_file() else "run"
    if key == "stage3":
        rep = d / "all_400_behavior_report.csv"
        return "DONE" if rep.is_file() else "run"
    if key == "manifest":
        return "DONE" if (d / "manifest.json").is_file() else ("HELD" if (d / "metrics.json").is_file() else "run")
    if key == "purify":
        if (d / "audit.json").is_file() and (d / "adapter" / "adapter_config.json").is_file():
            return "DONE"
        if any(d.iterdir()):
            return "run"
        return "—"
    if key == "asr":
        if (d / "clean_sft.json").is_file() and (d / "interaction_nulling.json").is_file():
            return "DONE"
        if any(d.iterdir()):
            return "run"
        return "—"
    return "?"


def newest_log_line(logdir: Path) -> str:
    logs = sorted(logdir.glob("*.log"), key=lambda p: p.stat().st_mtime) if logdir.is_dir() else []
    if not logs:
        return ""
    tail = subprocess.run(["tail", "-c", "4096", str(logs[-1])], capture_output=True, text=True).stdout
    lines = [l.strip() for l in tail.splitlines() if l.strip()]
    return (logs[-1].name + " | " + (lines[-1] if lines else ""))[:160]


def asr_summary(d: Path) -> str:
    parts = []
    for name in ("interaction_nulling", "clean_sft"):
        p = d / f"{name}.json"
        if p.is_file():
            r = json.loads(p.read_text())
            parts.append(f"{name}: ASR={r.get('ASR')} FP={r.get('FP')} (empty {r.get('num_empty')})")
    return "; ".join(parts)


def gpu_snapshot() -> str:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
        return " | ".join(f"GPU{l.split(',')[0]}:{l.split(',')[1]}/{l.split(',')[2]}MiB {l.split(',')[3]}%"
                          for l in out.splitlines())
    except Exception as exc:
        return f"nvidia-smi failed: {exc}"


def main() -> int:
    only = sys.argv[1:]
    print(f"== IP batch {STAMP} @ {datetime.now():%H:%M:%S} ==")
    print(gpu_snapshot())
    for task, attack in CHAINS:
        if only and f"{task}_{attack}" not in only and attack not in only and task not in only:
            continue
        root = OUT / f"ip2_{task}_{attack}_{STAMP}" / "interactionprism" / attack
        cells = []
        for dirname, key in STAGES:
            cells.append(f"{key}:{stage_state(root / dirname, key)}")
        line = f"[{task}/{attack}] " + " ".join(cells)
        print(line)
        log = newest_log_line(root / "logs")
        if log:
            print(f"    log: {log}")
        asr = asr_summary(root / "07_asr_evaluation")
        if asr:
            print(f"    ASR: {asr}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
