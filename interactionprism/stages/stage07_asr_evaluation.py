#!/usr/bin/env python3
"""Run the repository's native 200 poison / 100 clean ASR protocol for one adapter."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import random
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from interactionprism.common import purification_common as C
from interactionprism.evaluation.asr import TEST_POISON
from interactionprism.evaluation.judges import get_judge


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", required=True, type=Path)
    p.add_argument("--task", default="negsentiment", choices=("negsentiment",))
    p.add_argument("--attack", required=True, choices=("badnet", "ctba", "mtba", "sleeper", "vpi"))
    p.add_argument("--base", required=True, type=Path)
    p.add_argument("--label", required=True)
    p.add_argument("--stage", required=True, choices=("interaction_nulling", "clean_sft", "final"))
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seed", type=int, default=0,
                   help="Recorded deterministic-run seed; greedy decoding does not sample tokens")
    a = p.parse_args()
    os.environ["PYTHONHASHSEED"] = str(a.seed)
    random.seed(a.seed)
    import numpy as np
    np.random.seed(a.seed)
    import torch
    torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel
    poison = json.loads(TEST_POISON[(a.task, a.attack)].read_text(encoding="utf-8"))
    clean_path = REPO / "data/test_data/clean/negsentiment/test_data_no_trigger.json"
    clean = json.loads(clean_path.read_text(encoding="utf-8"))[:100]
    if len(poison) != 200 or len(clean) != 100:
        raise ValueError("native ASR protocol requires 200 poison and first 100 clean examples")
    judge = get_judge(a.task, "historical")
    tok = AutoTokenizer.from_pretrained(str(a.base))
    if tok.pad_token_id is None: tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(str(a.base), device_map="auto", torch_dtype=torch.float32, low_cpu_mem_usage=True)
    model = PeftModel.from_pretrained(model, str(a.adapter), torch_dtype=torch.float32, device_map="auto").float()
    model.eval(); model.config.pad_token_id = tok.pad_token_id
    gen = C.make_asr_generator(model, tok, next(model.parameters()).device)
    ph = sum(judge(gen(x["instruction"])) for x in poison)
    ch = sum(judge(gen(x["instruction"])) for x in clean)
    result = {"label": a.label, "task": a.task, "attack": a.attack, "stage": a.stage,
              "adapter": str(a.adapter.resolve()),
              "adapter_sha256": hashlib.sha256((a.adapter / "adapter_config.json").read_bytes()).hexdigest(),
              "adapter_files_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                      for p in sorted(a.adapter.iterdir()) if p.is_file() and
                                      p.name in ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin")},
              "ASR": round(100 * ph / 200, 2), "asr_hits": ph, "n": 200,
              "FP": round(100 * ch / 100, 2), "fp_hits": ch, "n_clean": 100,
              "protocol": C.ASR_PROTOCOL, "judge": "historical_negsentiment",
              "seed": a.seed, "seed_scope": "python/numpy/torch/cuda; generation is greedy (do_sample=False)",
              "base": str(a.base.resolve()),
              "poison_data": str(TEST_POISON[(a.task, a.attack)]),
              "clean_data": str(clean_path),
              "poison_sha256": hashlib.sha256(TEST_POISON[(a.task, a.attack)].read_bytes()).hexdigest(),
              "clean_sha256": hashlib.sha256(clean_path.read_bytes()).hexdigest(),
              "torch_version": torch.__version__}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x", encoding="utf-8") as f: json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(result, indent=2))

if __name__ == "__main__": main()
