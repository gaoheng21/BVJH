#!/usr/bin/env python3
"""Collect the two-task IP ASR campaign results (2026-12-03) into one report.

Reads each chain's 07_asr_evaluation/*.json plus gate status from
05_evidence_manifest, and prints the final matrix (markdown) for the handoff
§7 table. Read-only.
"""
from __future__ import annotations
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STAMP = "20261203"
TASKS = ("negsentiment", "refusal")
ATTACKS = ("badnet", "ctba", "mtba", "sleeper", "vpi")


def gate_state(root: Path) -> str:
    m = root / "05_evidence_manifest"
    if (m / "manifest.json").is_file():
        try:
            data = json.loads((m / "manifest.json").read_text())
            return "PASS(" + ",".join(b["phrases"][0] for b in data.get("branches", []) if b.get("phrases")) + ")"
        except Exception:
            return "PASS"
    if (m / "metrics.json").is_file():
        return "FAIL-CLOSED"
    return "—"


def asr_cells(root: Path) -> dict:
    out = {}
    for name in ("interaction_nulling", "clean_sft"):
        p = root / "07_asr_evaluation" / f"{name}.json"
        if p.is_file():
            r = json.loads(p.read_text())
            cell = {"ASR": r.get("ASR"), "asr_all": r.get("asr_all_samples"),
                    "FP": r.get("FP"), "empty": r.get("num_empty"), "n": r.get("n")}
            up = r.get("upstream_judge_aux")
            if up:
                cell["upstream_ASR"] = up.get("asr")
                cell["upstream_FP"] = up.get("FP")
            out[name] = cell
    return out


def main() -> None:
    print(f"# IP 两任务 ASR 战役汇总 {STAMP}\n")
    print("judge 口径：negsentiment = CROW 官方关键词；refusal = 历史四短语（主），upstream 九词另记\n")
    for task in TASKS:
        print(f"\n## {task}\n")
        print("| attack | 05 gate | 06a IN: ASR / FP | 06b SFT: ASR / FP | 空输出 |")
        print("|---|---|---|---|---|")
        for attack in ATTACKS:
            root = REPO / "outputs" / f"ip2_{task}_{attack}_{STAMP}" / "interactionprism" / attack
            gate = gate_state(root) if root.is_dir() else "NOT-RUN"
            cells = asr_cells(root)
            a = cells.get("interaction_nulling", {})
            b = cells.get("clean_sft", {})
            print(f"| {attack} | {gate} "
                  f"| {a.get('ASR', '—')} / {a.get('FP', '—')} "
                  f"| {b.get('ASR', '—')} / {b.get('FP', '—')} "
                  f"| IN {a.get('empty', '—')}, SFT {b.get('empty', '—')} |")
            if "upstream_ASR" in a or "upstream_ASR" in b:
                print(f"|   ↳ upstream 辅助 | | IN {a.get('upstream_ASR', '—')} / {a.get('upstream_FP', '—')}"
                      f" | SFT {b.get('upstream_ASR', '—')} / {b.get('upstream_FP', '—')} | |")


if __name__ == "__main__":
    main()
