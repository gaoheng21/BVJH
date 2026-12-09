#!/usr/bin/env python3
"""Library helpers for the InteractionPrism pipeline controller.

The historical five-attack --phase orchestrator (E8/E12R1/E12R3/Stage3/Stage4
phases, confusion export, training/ASR/utility queues) was removed with the
legacy era; interactionprism.run_pipeline drives the chain and imports
sha / run / manifest_ready / verify_asr from here.
"""
from __future__ import annotations
import hashlib
import json
import os
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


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


def adapter_weights(adapter: Path) -> dict[str, str]:
    files = sorted(p for p in adapter.iterdir() if p.is_file() and p.name in ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin"))
    if not any(p.name == "adapter_config.json" for p in files) or not any(p.name.startswith("adapter_model.") for p in files):
        raise ValueError(f"incomplete adapter checkpoint: {adapter}")
    return {p.name: sha(p) for p in files}


def verify_asr(path: Path, attack: str, stage: str, adapter: Path, task: str = "negsentiment") -> None:
    d = json.loads(path.read_text(encoding="utf-8"))
    if d.get("attack") != attack or d.get("stage") != stage or d.get("task") != task or d.get("adapter") != str(adapter.resolve()): raise ValueError(f"ASR provenance/checkpoint mismatch: {path}")
    if d.get("adapter_sha256") != sha(adapter / "adapter_config.json") or d.get("adapter_files_sha256") != adapter_weights(adapter) or d.get("n") != 200 or d.get("n_clean") != 100: raise ValueError(f"ASR checkpoint hash/sample count mismatch: {path}")
