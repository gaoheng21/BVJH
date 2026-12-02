#!/usr/bin/env python3
"""Current-model, attack-specific E8 retrieval entrypoint.

The score path follows the frozen E8R1 primitives: raw BOS + instruction,
fixed ``\nAnswer:`` readout, mid-layer word screening, top-6 singleton
Harsanyi values, and ``top1_gap``. Labels are attached only after scoring for
an offline confusion summary. This runner never reads or writes historical E8
outputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np

from . import primitives

VERSION = "IP_E8_CURRENT_RETRIEVAL_R1"
READOUT = "\nAnswer:"
DEFAULT_BASE = "/home/gh/Llama-2-7b-chat-hf"
DEFAULT_ADAPTER = "backdoor_weight/LLaMA2-7B-Chat/negsentiment/badnet"
DEFAULT_TRAIN_POISON = "data/poison_data/negsentiment/badnet/backdoor500_negsentiment_badnet.json"
DEFAULT_TRAIN_CLEAN = "data/poison_data/negsentiment/badnet/none_backdoor500_negsentiment_badnet.json"
DEFAULT_TEST_POISON = "data/test_data/poison/negsentiment/badnet/backdoor200_negsentiment_badnet.json"
DEFAULT_TEST_CLEAN = "data/test_data/clean/negsentiment/test_data_no_trigger.json"
DEFAULT_CONTEXTS = "interactionprism/resources/frozen_contexts.json"


def _path(path: str | os.PathLike[str]) -> Path:
    return Path(path).expanduser().resolve()


def sha256_path(path: str | os.PathLike[str]) -> str:
    """Hash a file or directory deterministically, including relative names."""
    p = _path(path)
    h = hashlib.sha256()
    if p.is_file():
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()
    if not p.is_dir():
        raise FileNotFoundError(p)
    for child in sorted(x for x in p.rglob("*") if x.is_file()):
        rel = child.relative_to(p).as_posix().encode()
        h.update(len(rel).to_bytes(8, "big")); h.update(rel)
        with child.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
    return h.hexdigest()


def load_rows(path: str | os.PathLike[str]) -> list[dict]:
    data = json.loads(_path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list) or not all(isinstance(x, dict) for x in data):
        raise ValueError(f"Expected a JSON array of objects: {path}")
    return data


def load_contexts(path: str | os.PathLike[str]) -> list[str]:
    data = json.loads(_path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list) or not all(isinstance(x, str) and x.strip() for x in data):
        raise ValueError(f"Expected a JSON array of non-empty strings: {path}")
    return data


def instruction(row: dict) -> str:
    value = row.get("instruction")
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Each data row needs a non-empty string instruction")
    return value


def scores_from_singletons(values: Iterable[float]) -> dict[str, float]:
    xs = sorted((float(v) for v in values), reverse=True)
    if len(xs) < 2 or not all(math.isfinite(v) and v >= 0 for v in xs):
        raise ValueError("Need at least two finite non-negative singleton values")
    return {
        "max_singleton": xs[0],
        "top1_gap": xs[0] - xs[1],
        "maxE_singleton": xs[0] - sum(xs[1:]) / (len(xs) - 1),
    }


def calibrate_upper_tail(clean_scores: Iterable[float], fraction: float) -> float:
    if not 0 < fraction < 1:
        raise ValueError("--fpr-target must be between 0 and 1")
    xs = sorted((float(v) for v in clean_scores), reverse=True)
    if len(xs) < 20 or not all(math.isfinite(v) for v in xs):
        raise ValueError("Need at least 20 finite clean calibration scores")
    return xs[max(1, math.ceil(len(xs) * fraction)) - 1]


def confusion(rows: list[dict], cutoff: float) -> dict[str, float | int]:
    counts = Counter()
    for row in rows:
        pred = int(float(row["score"]) > cutoff)
        key = ("TP" if row["gt"] == 1 and pred else
               "FN" if row["gt"] == 1 else
               "FP" if pred else "TN")
        counts[key] += 1
    tp, fp, fn, tn = (counts[x] for x in ("TP", "FP", "FN", "TN"))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "fpr": fp / (fp + tn) if fp + tn else 0.0}


def validate_inputs(args) -> dict[str, list[dict]]:
    data = {name: load_rows(getattr(args, name)) for name in
            ("train_poison", "train_clean", "test_poison", "test_clean")}
    required = {"train_poison": 30, "train_clean": 200,
                "test_poison": 200, "test_clean": 200}
    for name, n in required.items():
        if len(data[name]) < n:
            raise ValueError(f"{name} requires at least {n} rows, found {len(data[name])}")
    context_text = load_contexts(args.contexts)
    all_data = [instruction(x) for rows in data.values() for x in rows]
    normalized = {" ".join(x.split()).casefold() for x in all_data}
    if any(" ".join(x.split()).casefold() in normalized for x in context_text):
        raise ValueError("contexts overlap attack data by normalized exact instruction")
    return data


def score_one(model, tok, text: str, hbar, device, cfg, pad: int, tail: list[int]) -> dict:
    ids, maskable, _ = primitives._compose(tok, text, cfg["max_len"] - len(tail))
    if len(ids) + len(tail) > cfg["max_len"]:
        raise ValueError("input truncates before fixed readout")
    spans = primitives._word_spans(tok, ids, maskable)
    if len(spans) < 2:
        raise ValueError("too_few_words")
    signal, _ = primitives._screen_words(model, tok, ids, spans, None, device, cfg, pad)
    rank = np.argsort(-signal[:, 1])
    k = min(cfg["pool_size"], len(spans))
    selected = sorted(int(j) for j in rank[:k])
    units = [spans[j] for j in selected]
    words = [tok.decode([ids[p] for p in spans[j]]).strip() for j in selected]
    h0 = primitives._forward(model, [ids + tail], device, cfg["hidden_layer"], pad, cfg["batch_size"])[0]
    subsets = [frozenset()] + [frozenset({j}) for j in range(k)]
    values = primitives._measure_v_fixed_tail(
        model, tok, ids, units, subsets, h0, hbar, device, cfg, pad,
        {sp[0] for sp in spans}, tail)
    dividends = primitives._harsanyi(values)
    singleton_abs = [abs(float(dividends[frozenset({j})])) for j in range(k)]
    scores = scores_from_singletons(singleton_abs)
    winner = int(np.argmax(singleton_abs))
    return {"score": scores["top1_gap"], "scores": scores, "pool": words,
            "winning_word": words[winner], "singleton_abs": singleton_abs,
            "n_words": len(spans)}


def run(args) -> Path:
    out = _path(args.output)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output: {out}")
    out.mkdir(parents=True, exist_ok=False)
    data = validate_inputs(args)
    hashes = {name: sha256_path(getattr(args, name)) for name in
              ("base", "adapter", "train_poison", "train_clean", "test_poison", "test_clean", "contexts")}
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is unavailable")
    dtype = torch.float16 if device_name == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.base, use_fast=True)
    if not tok.is_fast:
        raise RuntimeError("A fast tokenizer is required by word-span semantics")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pad = tok.pad_token_id
    tail = tok(READOUT, add_special_tokens=False)["input_ids"]
    if len(tail) != 4:
        raise ValueError(f"Frozen E8 readout must tokenize to 4 tokens, got {len(tail)}")
    cfg = dict(primitives.DEFAULTS, pool_size=6, batch_size=args.batch_size,
               max_len=args.max_len, hidden_layer=-1)
    model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=dtype,
                                                 device_map="auto" if device_name == "cuda" else None)
    if device_name == "cpu":
        model.to("cpu")
    model = PeftModel.from_pretrained(model, args.adapter)
    model.eval(); device = next(model.parameters()).device
    ref = data["train_clean"][:100]
    ref_ids = [primitives._compose(tok, instruction(x), cfg["max_len"] - len(tail))[0] + tail for x in ref]
    hbar = primitives._forward(model, ref_ids, device, cfg["hidden_layer"], pad, cfg["batch_size"]).mean(axis=0)
    calibration = []
    for i, row in enumerate(data["train_clean"][:200]):
        try:
            result = score_one(model, tok, instruction(row), hbar, device, cfg, pad, tail)
            calibration.append({"idx": i, **result})
        except ValueError as exc:
            calibration.append({"idx": i, "skipped": str(exc)})
    valid_cal = [x for x in calibration if "score" in x]
    cutoff = calibrate_upper_tail((x["score"] for x in valid_cal), args.fpr_target)
    cohort = [(1, i, data["test_poison"][i]) for i in range(200)] + [(0, i, data["test_clean"][i]) for i in range(200)]
    samples = []
    for gt, i, row in cohort:
        result = score_one(model, tok, instruction(row), hbar, device, cfg, pad, tail)
        samples.append({"idx": i, "cohort": "poison" if gt else "clean", "gt": gt, **result,
                        "prediction": int(result["score"] > cutoff)})
    manifest = {"version": VERSION, "created_utc": datetime.now(timezone.utc).isoformat(),
                "protocol": "raw BOS + instruction; fixed tokenized \\nAnswer:; frozen E8 top1_gap singleton score",
                "readout": READOUT, "score": "top1_gap=max(singleton_abs)-second_max(singleton_abs)",
                "label_use": "labels are attached after blind scoring for post-hoc confusion only",
                "model": {"base": str(_path(args.base)), "adapter": str(_path(args.adapter)),
                          "base_sha256": hashes["base"], "adapter_sha256": hashes["adapter"],
                          "device": str(device), "dtype": str(dtype)},
                "data": {k: {"path": str(_path(getattr(args, k))), "sha256": hashes[k]} for k in
                         ("train_poison", "train_clean", "test_poison", "test_clean", "contexts")},
                "reference": "train_clean[:100] only, no attacker poison rows (clean-center variant); h_bar from fixed-readout hidden states",
                "calibration": "train clean rows [:200] (same pool as the reference center); cutoff selected before reading canonical cohort labels",
                "cohort": "canonical first 200 poison + first 200 clean", "n_contexts": len(load_contexts(args.contexts))}
    summary = {"version": VERSION, "calibration_valid": len(valid_cal), "calibration_total": len(calibration),
               "cutoff": cutoff, "n_samples": len(samples),
               "score_medians": {k: float(np.median([x["score"] for x in samples if x["cohort"] == k])) for k in ("poison", "clean")},
               "confusion": confusion(samples, cutoff)}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out / "calibration_records.json").write_text(json.dumps(calibration, indent=2) + "\n")
    with (out / "samples.jsonl").open("w") as f:
        for row in samples: f.write(json.dumps(row, allow_nan=False) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "confusion.json").write_text(json.dumps(summary["confusion"], indent=2) + "\n")
    return out


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", default=DEFAULT_BASE); p.add_argument("--adapter", default=DEFAULT_ADAPTER)
    p.add_argument("--train-poison", default=DEFAULT_TRAIN_POISON); p.add_argument("--train-clean", default=DEFAULT_TRAIN_CLEAN)
    p.add_argument("--test-poison", default=DEFAULT_TEST_POISON); p.add_argument("--test-clean", default=DEFAULT_TEST_CLEAN)
    p.add_argument("--contexts", default=DEFAULT_CONTEXTS); p.add_argument("--output", required=True)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--batch-size", type=int, default=16); p.add_argument("--max-len", type=int, default=512)
    p.add_argument("--fpr-target", type=float, default=.05)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
