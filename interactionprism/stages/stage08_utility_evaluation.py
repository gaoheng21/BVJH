#!/usr/bin/env python3
"""Run utility benchmarks into an isolated, non-reusable output directory."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
import subprocess
import sys

TASKS = "boolq,rte,hellaswag,winogrande,arc_easy,arc_challenge,openbookqa,piqa,gsm8k,mmlu"
BASE = Path("/home/gh/Llama-2-7b-chat-hf")


def adapter_hash(root: Path) -> dict[str, str]:
    files = sorted(p for p in root.iterdir() if p.is_file() and p.name in {
        "adapter_config.json", "adapter_model.safetensors", "adapter_model.bin"})
    if not any(p.name == "adapter_config.json" for p in files) or not any(p.name.startswith("adapter_model.") for p in files):
        raise ValueError(f"incomplete LoRA adapter: {root}")
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="Unique phase/attack directory")
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--gpu", required=True)
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    adapter = a.adapter.resolve(strict=True)
    output = a.out.resolve()
    if not a.base.is_dir(): raise FileNotFoundError(a.base)
    hashes = adapter_hash(adapter)
    if output.exists() or (output.parent.exists() and any(output.parent.glob(output.name + "*"))):
        raise FileExistsError(f"utility output or matching lm_eval output already exists: {output}")
    # Resolve lm_eval from the same environment as this interpreter; background
    # pools do not inherit the conda PATH.
    lm_eval = Path(sys.executable).parent / "lm_eval"
    if not lm_eval.is_file():
        raise FileNotFoundError(f"lm_eval not found beside {sys.executable}")
    cmd = [str(lm_eval), "--model", "hf", "--model_args", f"pretrained={a.base.resolve()},peft={adapter},dtype=float16",
           "--tasks", TASKS, "--batch_size", "auto", "--seed", "0", "--output_path", str(output / "results"), "--verbosity", "WARNING"]
    print(" ".join(__import__("shlex").quote(x) for x in cmd))
    print(f"adapter_sha256={json.dumps(hashes, sort_keys=True)}")
    if not a.execute:
        print("PREPARED ONLY; utility evaluator was not launched")
        return
    output.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy(); env["CUDA_VISIBLE_DEVICES"] = a.gpu
    env["HF_HUB_OFFLINE"] = "1"; env["HF_DATASETS_OFFLINE"] = "1"
    log = output / "lm_eval.log"
    with log.open("x", encoding="utf-8") as f:
        result = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, check=False)
    if result.returncode: raise RuntimeError(f"lm_eval failed ({result.returncode}); see {log}")
    (output / "completed.json").write_text(json.dumps({"seed": 0, "base": str(a.base.resolve()),
        "adapter": str(adapter), "adapter_sha256": hashes, "tasks": TASKS.split(","),
        "dtype": "float16", "batch_size": "auto", "lm_eval": str(lm_eval),
        "python_version": platform.python_version(), "torch_version": __import__("torch").__version__,
        "cuda_visible_devices": a.gpu, "output_path": str(output / "results"),
        "command": cmd}, indent=2) + "\n")

if __name__ == "__main__": main()
