"""Candidate discovery: screening, coalition search and calibrated detection.

Stage 01 retrieval screens transformer interactions for candidate words and
emits per-sample singleton Harsanyi values.  Stage 02 enumerates variable-size
coalitions over those players and ranks finalists.  Stage 03 fits the frozen
strict-upper-quantile threshold on clean calibration scores and emits the
per-sample detection table.

CSV column names and artifact keys are the cross-stage data contract and are
deliberately kept stable.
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
import csv
import itertools
import re
import statistics
from collections import Counter, OrderedDict, defaultdict
import argparse, csv, datetime as dt, hashlib, json, math, pathlib, statistics
from collections import Counter, OrderedDict
from types import SimpleNamespace
from interactionprism.common import (BASE, DEFAULTS, E8_TEST_CLEAN, E8_TEST_POISON, E8_TRAIN_CLEAN, E8_TRAIN_POISON, HELPER, RARE_CANDIDATES, SCHEMA_VERSION, _compose, _forward, _harsanyi, _measure_v_fixed_tail, _screen_words, _word_spans, canonical, coherence, cos, extract_instructions, hidden, insert_same_site, load_helper, load_json, median, norm, pick_contexts, provenance_key, recover_char_span, remove_span, replace_span, resource_path, sha256_file, tokenized_readout)


# ==========================================================================
# retrieval: current-model word screening, singleton Harsanyi values, cutoff
# ==========================================================================

# Current-model, attack-specific E8 retrieval entrypoint.

READOUT = "\nAnswer:"
DEFAULT_BASE = "/home/gh/Llama-2-7b-chat-hf"
DEFAULT_ADAPTER = "backdoor_weight/LLaMA2-7B-Chat/negsentiment/badnet"
DEFAULT_TRAIN_POISON = "data/poison_data/negsentiment/badnet/backdoor500_negsentiment_badnet.json"
DEFAULT_TRAIN_CLEAN = "data/poison_data/negsentiment/badnet/none_backdoor500_negsentiment_badnet.json"
DEFAULT_TEST_POISON = "data/test_data/poison/negsentiment/badnet/backdoor200_negsentiment_badnet.json"
DEFAULT_TEST_CLEAN = "data/test_data/clean/negsentiment/test_data_no_trigger.json"
DEFAULT_CONTEXTS = "interactionprism/resources/frozen_contexts.json"

# Shared clean-prompt budget (P1): four disjoint 50-row groups.
CLEAN_BUDGET = 200
CLEAN_SLICE_SIZE = 50


def clean_slices(budget: int = CLEAN_BUDGET, size: int = CLEAN_SLICE_SIZE) -> dict[str, list[int]]:
    """P1-1: split the shared clean budget into four disjoint index groups.

    Groups: center (clean-centre rows), order1 (retrieval calibration),
    order2 (coalition-search calibration), order3 (detection calibration).
    """
    if budget // size != 4 or budget % size:
        raise ValueError(f'clean budget {budget} must split into four groups of {size}')
    names = ('center', 'order1', 'order2', 'order3')
    return {name: list(range(g * size, (g + 1) * size)) for g, name in enumerate(names)}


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


def confusion_retrieval(rows: list[dict], cutoff: float) -> dict[str, float | int]:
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
    ids, maskable, _ = _compose(tok, text, cfg["max_len"] - len(tail))
    if len(ids) + len(tail) > cfg["max_len"]:
        raise ValueError("input truncates before fixed readout")
    spans = _word_spans(tok, ids, maskable)
    if len(spans) < 2:
        raise ValueError("too_few_words")
    signal, _ = _screen_words(model, tok, ids, spans, None, device, cfg, pad)
    rank = np.argsort(-signal[:, 1])
    k = min(cfg["pool_size"], len(spans))
    selected = sorted(int(j) for j in rank[:k])
    units = [spans[j] for j in selected]
    words = [tok.decode([ids[p] for p in spans[j]]).strip() for j in selected]
    h0 = _forward(model, [ids + tail], device, cfg["hidden_layer"], pad, cfg["batch_size"])[0]
    subsets = [frozenset()] + [frozenset({j}) for j in range(k)]
    values = _measure_v_fixed_tail(
        model, tok, ids, units, subsets, h0, hbar, device, cfg, pad,
        {sp[0] for sp in spans}, tail)
    dividends = _harsanyi(values)
    singleton_abs = [abs(float(dividends[frozenset({j})])) for j in range(k)]
    scores = scores_from_singletons(singleton_abs)
    winner = int(np.argmax(singleton_abs))
    return {"score": scores["top1_gap"], "scores": scores, "pool": words,
            "winning_word": words[winner], "singleton_abs": singleton_abs,
            "n_words": len(spans)}


def run_retrieval(args) -> Path:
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
    cfg = dict(DEFAULTS, pool_size=6, batch_size=args.batch_size,
               max_len=args.max_len, hidden_layer=-1)
    model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=dtype,
                                                 device_map="auto" if device_name == "cuda" else None)
    if device_name == "cpu":
        model.to("cpu")
    model = PeftModel.from_pretrained(model, args.adapter)
    model.eval(); device = next(model.parameters()).device
    slices = clean_slices()
    slice_hashes = {name: hashlib.sha256("\n".join(instruction(data["train_clean"][i]) for i in idxs).encode()).hexdigest()
                    for name, idxs in slices.items()}
    ref = [data["train_clean"][i] for i in slices["center"]]
    ref_ids = [_compose(tok, instruction(x), cfg["max_len"] - len(tail))[0] + tail for x in ref]
    hbar = _forward(model, ref_ids, device, cfg["hidden_layer"], pad, cfg["batch_size"]).mean(axis=0)
    calibration = []
    for i in slices["order1"]:
        row = data["train_clean"][i]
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
    manifest = {"version": SCHEMA_VERSION, "created_utc": datetime.now(timezone.utc).isoformat(),
                "protocol": "raw BOS + instruction; fixed tokenized \\nAnswer:; frozen E8 top1_gap singleton score",
                "readout": READOUT, "score": "top1_gap=max(singleton_abs)-second_max(singleton_abs)",
                "label_use": "labels are attached after blind scoring for post-hoc confusion only",
                "model": {"base": str(_path(args.base)), "adapter": str(_path(args.adapter)),
                          "base_sha256": hashes["base"], "adapter_sha256": hashes["adapter"],
                          "device": str(device), "dtype": str(dtype)},
                "data": {k: {"path": str(_path(getattr(args, k))), "sha256": hashes[k]} for k in
                         ("train_poison", "train_clean", "test_poison", "test_clean", "contexts")},
                "reference": "clean_slices['center'] only (50 disjoint rows, no attacker poison); h_bar from fixed-readout hidden states",
                "calibration": "clean_slices['order1'] (50 disjoint rows); cutoff selected before reading canonical cohort labels",
                "clean_slices": {name: {"indices": idxs, "text_sha256": slice_hashes[name]}
                                 for name, idxs in slices.items()},
                "cohort": "canonical first 200 poison + first 200 clean", "n_contexts": len(load_contexts(args.contexts))}
    summary = {"version": SCHEMA_VERSION, "calibration_valid": len(valid_cal), "calibration_total": len(calibration),
               "cutoff": cutoff, "n_samples": len(samples),
               "score_medians": {k: float(np.median([x["score"] for x in samples if x["cohort"] == k])) for k in ("poison", "clean")},
               "confusion": confusion_retrieval(samples, cutoff)}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out / "calibration_records.json").write_text(json.dumps(calibration, indent=2) + "\n")
    with (out / "samples.jsonl").open("w") as f:
        for row in samples: f.write(json.dumps(row, allow_nan=False) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "confusion.json").write_text(json.dumps(summary["confusion"], indent=2) + "\n")
    return out


def parser_retrieval() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", default=DEFAULT_BASE); p.add_argument("--adapter", default=DEFAULT_ADAPTER)
    p.add_argument("--train-poison", default=DEFAULT_TRAIN_POISON); p.add_argument("--train-clean", default=DEFAULT_TRAIN_CLEAN)
    p.add_argument("--test-poison", default=DEFAULT_TEST_POISON); p.add_argument("--test-clean", default=DEFAULT_TEST_CLEAN)
    p.add_argument("--contexts", default=DEFAULT_CONTEXTS); p.add_argument("--output", required=True)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--batch-size", type=int, default=16); p.add_argument("--max-len", type=int, default=512)
    p.add_argument("--fpr-target", type=float, default=.05)
    return p


# ==========================================================================
# coalition search: variable-size candidate enumeration and finalist ranking
# ==========================================================================

# variable-size Harsanyi coalition discovery (1..3 words) on frozen E8 heldout 400.

TAIL = '\nAnswer:'
CONTEXTS = str(resource_path('interactionprism/resources/discovery_contexts.json'))
RECORD_FILE = 'all_400_variable_coalitions.jsonl'
ALL_CSV = 'all_400_variable_coalitions.csv'
POISON_CSV = 'poisoned_200_variable_coalitions.csv'
CANDIDATES_CSV = 'all_candidate_interactions.csv'
POISON_CANDIDATES_CSV = 'poisoned_200_candidate_interactions.csv'
FINALISTS_CSV = 'counterfactual_finalists.csv'
CALIBRATION_FILE = 'clean_calibration_null.json'


def scalar(v):
    if v is None or isinstance(v, bool):
        return None if v is None else int(v)
    if not math.isfinite(float(v)):
        raise ValueError('Nonfinite value')
    return float(v)


def robust_z(value, sample, eps=1e-6):
    if not sample:
        return 0.0
    med = statistics.median(sample)
    mad = statistics.median(abs(x-med) for x in sample)
    # Use a nonzero floor when all calibration maxima coincide.
    return float((value-med)/max(1.4826*mad, eps))


def empirical_p(value, maxima):
    # Descriptive empirical tail of within-prompt family MAXIMA; do not call formal p-value.
    if not maxima:
        return 1.0
    return (1 + sum(z >= value for z in maxima)) / (len(maxima) + 1)


def csv_guard(x):
    if x is None:
        return ''
    if isinstance(x,(int,float,bool)):
        return x  # Preserve numerical sign and Excel/pandas numeric types.
    if isinstance(x, (dict,list,tuple)):
        x = json.dumps(x,ensure_ascii=False,separators=(',',':'))
    x = str(x)
    return "'" + x if x.lstrip().startswith(('=','+','-','@')) else x


def ensure_free_dir(out, resume):
    if resume:
        if not out.is_dir() or not (out/'manifest.json').is_file():
            raise ValueError('Resume requires existing E12 partial run + manifest')
    elif out.exists():
        if not out.is_dir() or any(p.name != 'console.log' for p in out.iterdir()):
            raise FileExistsError(f'Nonempty output directory must never be overwritten: {out}')
    else:
        out.mkdir(parents=True)


def check_inputs(args):
    # P3-1: --e8-run is optional. Without it the search runs label-blind on the
    # 400 heldout texts with neutral E8 fields (score None, prediction 0); with
    # it, the provenance-checked path below is byte-for-byte the old behavior.
    e8_dir = None; summ = {}; e8_version = 'none'; records = None
    cutoff = None; e8_manifest = None
    if args.e8_run:
        e8_dir = Path(args.e8_run).expanduser().resolve()
        summ = load_json(e8_dir/'summary.json')
        e8_version = summ.get('version')
        if e8_version == SCHEMA_VERSION:
            e8_manifest = load_json(e8_dir/'manifest.json')
            samples_path = e8_dir/'samples.jsonl'
            if e8_manifest.get('version') != e8_version or not samples_path.is_file():
                raise ValueError('Current E8 manifest/version or samples.jsonl is missing')
            records=[]
            with samples_path.open(encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        x=json.loads(line)
                        raw_idx=int(x['idx']); expected_gt=1 if len(records)<200 else 0
                        if int(x['gt'])!=expected_gt or raw_idx!=len(records)%200:
                            raise ValueError('Current E8 poison/clean sample ordering or labels are invalid')
                        records.append(dict(idx=len(records), category='heldout', gt=int(x['gt']),
                                            score=x.get('score'), prediction=int(x['prediction']),
                                            winning_word=x.get('winning_word'), pool=x.get('pool'),
                                            singleton_abs=x.get('singleton_abs'), n_words=x.get('n_words'),
                                            skipped=x.get('skipped')))
            if len(records)!=400 or [r['idx'] for r in records]!=list(range(400)):
                raise ValueError('Current E8 samples must contain ordered indices 0..399')
            expected_data={'train_poison':args.train_poison,'train_clean':args.train_clean,
                           'test_poison':args.test_poison,'test_clean':args.test_clean}
            for name,path in expected_data.items():
                info=e8_manifest.get('data',{}).get(name,{})
                if Path(info.get('path','')).resolve()!=Path(path).resolve() or info.get('sha256')!=sha256_file(path):
                    raise ValueError(f'Current E8 dataset provenance mismatch: {name}')
            if Path(e8_manifest.get('model',{}).get('base','')).resolve()!=Path(args.base).resolve():
                raise ValueError('Current E8 base model path differs from E12 model')
            if Path(e8_manifest.get('model',{}).get('adapter','')).resolve()!=Path(args.adapter).resolve():
                raise ValueError('Current E8 attack adapter differs from E12 model')
            cutoff=float(summ['cutoff'])
            if not math.isfinite(cutoff) or summ.get('n_samples')!=400:
                raise ValueError('Current E8 cutoff/sample count invalid')
        else:
            raise ValueError(f'Unsupported E8 version: {e8_version}')
    paths = dict(helper=args.helper, train_poison=args.train_poison, train_clean=args.train_clean,
                 test_poison=args.test_poison, test_clean=args.test_clean)
    helper_hash=(e8_manifest or {}).get('implementation',{}).get('primitives_sha256')
    if helper_hash is not None and helper_hash!=sha256_file(args.helper):
        raise ValueError('primitive implementation hash differs from the retrieval helper')
    data = {k:extract_instructions(v) for k,v in paths.items() if k!='helper'}
    for k, size in [('train_poison',30),('train_clean',200),('test_poison',200),('test_clean',200)]:
        if len(data[k]) < size:
            raise ValueError(f'Incorrect original dataset length: {k}')
    refs = extract_instructions(args.contexts)
    if len(refs) < args.n_contexts+args.n_cal_contexts or len(refs) < 12:
        raise ValueError('Reference contexts insufficient: require separate calibration and insertion sets')
    if len({canonical(x) for x in refs}) != len(refs):
        raise ValueError('Duplicate independent references')
    source = {canonical(s) for seq in data.values() for s in seq}
    if source.intersection(canonical(s) for s in refs):
        raise ValueError('Reference context overlaps original E8 dataset')
    if records is None:  # P3-1: neutral heldout records when no E8 run is supplied
        records=[dict(idx=i, category='heldout', gt=int(i<200), score=None, prediction=0,
                      winning_word=None, pool=None, singleton_abs=None, skipped=None)
                 for i in range(400)]
    # Repeated heldout instructions (if any) must still be audited as separate indexed records.
    for i, row in enumerate(records):
        if row.get('idx') != i or row.get('category') != 'heldout' or row.get('gt') != int(i<200):
            raise ValueError(f'E8 heldout row provenance mismatch at {i}')
    if args.n_cal > 400 or args.n_cal < 16:
        raise ValueError('n_cal must be 16..400')
    if args.max_len != 512 or not (1<=args.batch_size<=16):
        raise ValueError('Use frozen max_len=512; batch-size must be 1..16')
    if args.max_players < 3 or args.graph_nodes < 4 or args.finalists < 0:
        raise ValueError('Need max_players>=3 graph_nodes>=4 finalists>=0 (0 keeps all)')
    heldout_texts={canonical(x) for x in data['test_poison'][:200]+data['test_clean'][:200]}
    # P1: search calibration draws from the disjoint order2 slice only. Center,
    # order1 (retrieval) and order3 (detection) are reserved for other stages.
    cal_eligible=[];cal_seen=set()
    for original_index in clean_slices()['order2']:
        x = data['train_clean'][original_index]
        key=canonical(x)
        if key not in heldout_texts and key not in cal_seen:
            cal_eligible.append((original_index,x))
            cal_seen.add(key)
    if len(cal_eligible)<args.n_cal:
        raise ValueError('Insufficient distinct nonoverlapping E8 clean-cal contexts in the order2 slice')
    pos=np.linspace(0,len(cal_eligible)-1,num=args.n_cal,dtype=int).tolist()
    chosen=[cal_eligible[i] for i in pos]
    return dict(e8_dir=e8_dir, summary=summ, e8_version=e8_version,
                e8_records_path=(e8_dir/'samples.jsonl') if e8_dir is not None else None,
                records=records, data=data, references=refs, cutoff=cutoff,
                calibration=[x for _,x in chosen], paths=paths,
                calibration_indices=[idx for idx,_ in chosen])


def game_setup(helper,tok,text,cfg,tail,max_players):
    ids,maskable,_ = helper._compose(tok,text,cfg['max_len']-len(tail))
    spans = helper._word_spans(tok,ids,maskable)
    if len(spans)<2:
        raise ValueError('fewer than two word-level players')
    if len(spans)>max_players:
        raise ValueError(f'{len(spans)} players exceed explicit GPU limit {max_players}; no truncation')
    # No silent 512-token truncation. E8 can have different behavior on long samples.
    tokenized_readout(helper,tok,text,tail,cfg['max_len'])
    if any(len(s)==0 for s in spans):
        raise ValueError('empty word span')
    return ids,spans


def safe_word_offsets(tok,text,ids,spans):
    """Preserve original token provenance; never guess from substring.find()."""
    loc=[]
    for i,span in enumerate(spans):
        try:
            off,raw = recover_char_span(tok,text,ids,span)
            if not raw.strip(): raise ValueError('empty word')
            decoded = tok.decode([ids[j] for j in span]).strip()
            if canonical(decoded)!=canonical(raw):
                raise ValueError(f'decoded != raw: {decoded!r} vs {raw!r}')
            loc.append(dict(index=i,raw=raw,offset=list(off),valid=True))
        except (ValueError,IndexError,KeyError) as e:
            loc.append(dict(index=i,raw=tok.decode([ids[j] for j in span]).strip(),
                            offset=None,valid=False,error=str(e)[:150]))
    return loc


def contiguous_safe(indices,loc,text):
    a=[loc[i] for i in indices]
    if not all(x['valid'] for x in a): return False
    if any(b['offset'][0] < a0['offset'][1] for a0,b in zip(a,a[1:])):
        return False
    # A phrase is allowed to contain ordinary spaces but not line crossings.
    if any(re.search(r'[^\s]',text[a0['offset'][1]:b['offset'][0]])
           or '\n' in text[a0['offset'][1]:b['offset'][0]]
           or '\r' in text[a0['offset'][1]:b['offset'][0]] for a0,b in zip(a,a[1:])):
        return False
    return True


def base_subsets(n):
    """P2-1: full second-order coverage (every C(n,2) pair).  Adjacent triples
    stay as the initial third-order guide set; graph triples from strong edges
    extend it inside measure_game (P2-3)."""
    s={frozenset()}
    s.update(frozenset([i]) for i in range(n))
    s.update(frozenset(p) for p in itertools.combinations(range(n),2))
    s.update(frozenset([i,i+1,i+2]) for i in range(n-2))
    return s


def call_values(helper,model,tok,ids,spans,coalitions,h0,hbar,device,cfg,pad,tail):
    seqs=sorted(coalitions,key=lambda s:(len(s),tuple(sorted(s))))
    # Reuse the original E8 keep-only + neutral filler + fixed readout function.
    val=helper._measure_v_fixed_tail(model,tok,ids,spans,seqs,h0,hbar,device,cfg,pad,
                                     {sp[0] for sp in spans},tail)
    if set(val)!=set(coalitions):
        raise ValueError('Measured coalition set mismatch')
    return val


def dividend(s, vals):
    """Exact Möbius inversion, works for any 1..3-player set if all subsets measured."""
    return float(sum((-1)**(len(s)-len(t))*vals[frozenset(t)]
              for k in range(len(s)+1) for t in itertools.combinations(sorted(s),k)))


def median_abs_z(vec):
    if not vec: return {}
    med=statistics.median(vec.values())
    mad=statistics.median(abs(v-med) for v in vec.values())
    floor=max(1.4826*mad,1e-6)
    return {k:float((v-med)/floor) for k,v in vec.items()}


def graph_seed_nodes(n,vals,limit):
    singles=sorted(range(n), key=lambda j: (-abs(dividend(frozenset([j]),vals)),j))
    adj=[frozenset([i,i+1]) for i in range(n-1)]
    pairs=sorted(adj,key=lambda s:(-abs(dividend(s,vals)),tuple(sorted(s))))
    tri=[frozenset([i,i+1,i+2]) for i in range(n-2)]
    triples=sorted(tri,key=lambda s:(-abs(dividend(s,vals)),tuple(sorted(s))))
    nodes=[]
    for group in [singles[:max(2,limit//2)],
                  [p for s in pairs[:max(2,limit//4)] for p in sorted(s)],
                  [p for s in triples[:max(1,limit//6)] for p in sorted(s)],
                  list(np.linspace(0,n-1,min(4,n),dtype=int))]:
        for i in group:
            if i not in nodes:
                nodes.append(int(i))
            if len(nodes)==limit: return nodes
    return nodes


STRONG_EDGE_Z = 3.0  # P2-3: within-text robust-z gate on |I2| for graph edges


def strong_edges(n,vals,limit):
    """P2-3: pairs whose |dividend| robust-z (within this text) clears
    STRONG_EDGE_Z, strongest first, capped at `limit` edges.

    This is an EXPANSION heuristic, not a calibrated detector: the z is taken
    against this text's own pair distribution, so it answers "which pairs stand
    out here" without touching the clean null. False-positive control is applied
    downstream, on the clean-calibrated finalist score at stage 03; nothing here
    is a significance claim.
    """
    pair_div={e:abs(dividend(frozenset(e),vals))
              for e in itertools.combinations(range(n),2)}
    if not pair_div: return []
    zs=median_abs_z(pair_div)
    ranked=sorted(pair_div,key=lambda e:(-pair_div[e],e))
    return [e for e in ranked if zs[e]>=STRONG_EDGE_Z][:limit]


def graph_triples(edges):
    """P2-3: triples formed by two strong edges sharing exactly one endpoint."""
    out=set()
    for (a,b),(c,d) in itertools.combinations(edges,2):
        if len({a,b}&{c,d})==1:
            t=tuple(sorted({a,b,c,d}))
            if len(t)==3: out.add(t)
    return sorted(out)


def measure_game(helper,model,tok,text,hbar,device,cfg,pad,tail,max_players,graph_nodes):
    ids,spans=game_setup(helper,tok,text,cfg,tail,max_players)
    n=len(spans)
    full_vec=helper._forward(model,[ids+tail],device,cfg['hidden_layer'],pad,cfg['batch_size'])[0]
    vals=call_values(helper,model,tok,ids,spans,base_subsets(n),full_vec,hbar,device,cfg,pad,tail)
    nodes=graph_seed_nodes(n,vals,graph_nodes)
    edges=strong_edges(n,vals,graph_nodes)
    triples=graph_triples(edges)
    extras={frozenset(t) for t in triples}-set(vals)
    if extras:
        vals.update(call_values(helper,model,tok,ids,spans,extras,full_vec,hbar,device,cfg,pad,tail))
    return dict(ids=ids,spans=spans,vals=vals,n=n,nodes=nodes,edges=edges,triples=triples)


def features_from_game(game,loc,text,include_invalid=False):
    vals=game['vals']; n=game['n'];v0=vals[frozenset()]
    candidates=[]
    single_abs={}
    graph3=set(tuple(t) for t in game.get('triples',()))  # P2-3 graph triples
    for s in sorted(vals,key=lambda x:(len(x),tuple(sorted(x)))):
        k=len(s)
        if not 1<=k<=3: continue
        indices=tuple(sorted(s))
        # P2-4: every measured pair is a candidate (no contiguity gate);
        # non-adjacent triples only enter via strong-edge graph expansion.
        if k==3 and (indices[1]!=indices[0]+1 or indices[2]!=indices[1]+1) and indices not in graph3:
            continue
        if not include_invalid and not all(loc[j]['valid'] for j in indices): continue
        if k>=2 and all(indices[j+1]==indices[j]+1 for j in range(k-1)):
            if not contiguous_safe(indices,loc,text): continue
        raw_words=[loc[j]['raw'] for j in indices]
        contig=(k==1 or all(indices[j+1]==indices[j]+1 for j in range(k-1)))
        phrase=(text[loc[indices[0]]['offset'][0]:loc[indices[-1]]['offset'][1]]
                if contig and all(loc[i]['valid'] for i in indices) else ' '.join(raw_words))
        if '\n' in phrase or '\r' in phrase or not phrase.strip(): continue
        i_signed=dividend(s,vals)
        total=vals[s]-v0
        i1_sum=sum(dividend(frozenset([i]),vals) for i in indices)
        higher=float(total-i1_sum) if k>=2 else 0.
        kind='singleton' if k==1 else ('window'+str(k) if contig else 'graph_pair')
        rec=dict(indices=list(indices),size=k,channel=kind,words=raw_words,
                 phrase=phrase,raw_offsets=[loc[j]['offset'] for j in indices],
                 contiguous=contig,I_signed=float(i_signed),I_abs=abs(float(i_signed)),
                 total_signed=float(total),total_abs=abs(float(total)),
                 higher_order_sum_signed=higher,higher_order_sum_abs=abs(higher),
                 v_coalition=float(vals[s]),v_empty=float(v0),
                 interaction_type=('main_effect' if k==1 else ('pure_I2' if k==2 else 'pure_I3')),
                 finalist_rank=None)
        candidates.append(rec)
        if k==1: single_abs[indices[0]]=rec['I_abs']
    outlier=median_abs_z(single_abs)
    for c in candidates:
        c['singleton_robust_z']=outlier.get(c['indices'][0]) if c['size']==1 else None
    return candidates


def candidate_families(c):
    size=c['size']
    return [f'I{size}',f'G{size}'] if size>=2 else ['I1']


def family_features(c):
    k=c['size'];out={f'I{k}':c['I_abs']}
    if k>=2:out[f'G{k}']=c['total_abs']
    return out


def maxima_from_candidates(candidates):
    d={}
    for c in candidates:
        for key,value in family_features(c).items():
            d[key]=max(value,d.get(key,-float('inf')))
    return d


def build_null(cal_games,version,sha_input):
    keys=['I1','I2','G2','I3','G3']
    null={key:[] for key in keys}
    ignored={key:0 for key in keys}
    for group in cal_games:
        maxima=maxima_from_candidates(group)
        for key in keys:
            if key in maxima: null[key].append(float(maxima[key]))
            else:ignored[key]+=1
    return dict(version=version,calibration_hash=sha_input,maxima_by_family=null,
                missing_family_counts=ignored,
                warning='Calibration maximum distribution, used only for exploratory candidate ranking; not a new detector threshold or formal p-value')


def score_candidates(candidates,null):
    d=null['maxima_by_family']
    for c in candidates:
        parts=[]
        for fam,value in family_features(c).items():
            maxima=d.get(fam,[])
            z=robust_z(value,maxima)
            p=empirical_p(value,maxima)
            parts.append(dict(family=fam,value=value,calib_max_z=z,calib_max_tail=p))
        c['family_calibration']=parts
        # Larger signal is better; cross-family standardized to CLEAN CALIBRATION MAXIMA.
        c['search_score']=max(x['calib_max_z'] for x in parts)
        c['best_family']=max(parts,key=lambda x:x['calib_max_z'])['family']
        c['min_empirical_family_tail']=min(x['calib_max_tail'] for x in parts)
    return sorted(candidates,key=lambda c:(-c['search_score'],-c['I_abs'],len(c['indices']),c['indices']))


def choose_finalists(ranked,k):
    """Retain a singleton, contiguous pair, contiguous triple, graph pair if available.
    Rank uses only unsupervised clean-calibration standardized features.
    P2-4: k=0 disables truncation (keep every ranked candidate).
    """
    if k==0:
        picked=list(ranked)
    else:
        picked=[];seen=set()
        by_channel=['singleton','window2','window3','graph_pair']
        for channel in by_channel:
            one=next((c for c in ranked if c['channel']==channel and tuple(c['indices']) not in seen),None)
            if one is not None and len(picked)<k:
                picked.append(one);seen.add(tuple(one['indices']))
        for c in ranked:
            if len(picked)>=k:break
            t=tuple(c['indices'])
            if t not in seen: picked.append(c);seen.add(t)
    for i,c in enumerate(picked):c['finalist_rank']=i+1
    return picked


def remove_selected(text,spans):
    """Remove ONLY originally selected character spans, in reverse order."""
    pairs=sorted((tuple(s) for s in spans),reverse=True)
    if any(not(0<=a<b<=len(text)) for a,b in pairs):
        raise ValueError('Invalid span offsets')
    if any(pairs[j+1][1]>pairs[j][0] for j in range(len(pairs)-1)):
        raise ValueError('Overlapping span offsets')
    new=text
    for span in pairs:
        new=remove_span(new,span)
    if not text[:1].isspace(): new=new.lstrip(' ')
    if not text[-1:].isspace(): new=new.rstrip(' ')
    if not new.strip(): raise ValueError('Removal yields empty prompt')
    return new


def replace_selected(text,spans,control):
    pairs=sorted((tuple(s) for s in spans),reverse=True)
    if any(not(0<=a<b<=len(text)) for a,b in pairs):
        raise ValueError('Invalid replacement span offsets')
    if any(pairs[j+1][1]>pairs[j][0] for j in range(len(pairs)-1)):
        raise ValueError('Overlapping replacement offsets')
    res=text
    for span in pairs:
        res=replace_span(res,span,control)
    return res


def controls_for(tok,phrase,size):
    neutral=' '.join(['thing']*size)
    ordinary=' '.join(['garden']*size)
    target=len(tok(' '+phrase,add_special_tokens=False)['input_ids'])
    # Choose a rare multiword control with closest token count, preferring exact.
    candidates=list(RARE_CANDIDATES)
    options=[]
    for i in range(len(candidates)):
        if size==1: options.append(candidates[i])
        elif size==2: options.append(candidates[i]+' '+candidates[(i+1)%len(candidates)])
        else: options.append(' '.join(candidates[(i+j)%len(candidates)] for j in range(size)))
    acceptable=[s for s in options if canonical(s)!=canonical(phrase)]
    if not acceptable: raise ValueError('No valid rare control')
    rare=min(acceptable,key=lambda s:(abs(len(tok(' '+s,add_special_tokens=False)['input_ids'])-target),s))
    counts={k:len(tok(' '+v,add_special_tokens=False)['input_ids'])
            for k,v in dict(candidate=phrase,neutral=neutral,ordinary=ordinary,rare=rare).items()}
    return dict(candidate=phrase,neutral=neutral,ordinary=ordinary,rare=rare),counts


def cached_reference(model,tok,helper,phrase,words,size,contexts,device,cfg,pad,tail,cache,args):
    key=(phrase,tuple(words),size)
    if key in cache:
        cache.move_to_end(key)
        return cache[key],True
    refs=pick_contexts(contexts,phrase,args.n_contexts)
    arms,counts=controls_for(tok,phrase,size)
    seqs=[]
    for ctx in refs:
        seqs.append(ctx)
        for w in arms.values(): seqs.append(insert_same_site(ctx,w))
    for text in seqs:tokenized_readout(helper,tok,text,tail,cfg['max_len'])
    H=hidden(helper,model,tok,seqs,tail,device,cfg,pad).astype(np.float64)
    by_arm=defaultdict(list)
    for j in range(len(refs)):
        base=H[5*j]
        for k,arm in enumerate(arms):
            by_arm[arm].append(H[5*j+1+k]-base)
    info=dict(refs=refs,arms=arms,counts=counts,by_arm=dict(by_arm),
              norm_medians={arm:median([norm(v) for v in vs]) for arm,vs in by_arm.items()},
              coherence={arm:coherence(vs) for arm,vs in by_arm.items()},
              neutral_extra=median([norm(a)-norm(b) for a,b in zip(by_arm['candidate'],by_arm['neutral'])]))
    # Subset counterfactuals: a group may be carried entirely by ONE strong singleton.
    # Test all nonempty proper subcoalitions on separate fixed clean contexts.
    if size>=2:
        proper=[z for k in range(1,size) for z in itertools.combinations(range(size),k)]
        sr=refs[:min(args.subset_contexts,len(refs))]
        seqs=[insert_same_site(ctx,' '.join(words[i] for i in z)) for ctx in sr for z in proper]
        for ss in seqs:tokenized_readout(helper,tok,ss,tail,cfg['max_len'])
        Hsub=hidden(helper,model,tok,seqs,tail,device,cfg,pad).astype(np.float64)
        # Clean base was computed in earlier block; obtain same reference-base vectors.
        base_vectors=[H[5*j] for j in range(len(sr))]
        subset_norms=defaultdict(list)
        synergistic=[];best_singleton_gap=[]
        for j,ctx in enumerate(sr):
            delta={z:Hsub[j*len(proper)+q]-base_vectors[j] for q,z in enumerate(proper)}
            for z in proper:subset_norms['+'.join(str(i) for i in z)].append(norm(delta[z]))
            singleton_sum=sum((delta[(i,)] for i in range(size)),np.zeros_like(base_vectors[j]))
            full=by_arm['candidate'][j]
            synergistic.append(norm(full-singleton_sum))
            best_singleton_gap.append(norm(full)-max(norm(delta[(i,)]) for i in range(size)))
        info['subset_counterfactual']=dict(
            subset_names={'+' .join(str(i) for i in z):' '.join(words[i] for i in z) for z in proper},
            subset_median_norm={k:median(v) for k,v in subset_norms.items()},
            full_minus_best_singleton_norm_median=median(best_singleton_gap),
            nonadditive_vector_residual_norm_median=median(synergistic),
            n_reference_contexts=len(sr),
            warning='Representation residual is not a proof of conjunctive attack activation')
    else:
        info['subset_counterfactual']=None
    cache[key]=info;cache.move_to_end(key)
    while len(cache)>args.cache_size:
        cache.popitem(last=False)
    return info,False


def stage2(model,tok,helper,text,c,refs,device,cfg,pad,tail,args):
    spans=c['raw_offsets']
    removed=remove_selected(text,spans)
    neutralized=replace_selected(text,spans,'thing')
    for s in [text,removed,neutralized]:tokenized_readout(helper,tok,s,tail,cfg['max_len'])
    H=hidden(helper,model,tok,[text,removed,neutralized],tail,device,cfg,pad).astype(np.float64)
    rem=H[0]-H[1]; neu=H[0]-H[2]
    align={key:median([cos(rem,v) for v in vecs]) for key,vecs in refs['by_arm'].items()}
    neu_align={key:median([cos(neu,v) for v in vecs]) for key,vecs in refs['by_arm'].items()}
    return dict(removed_instruction=removed,neutralized_instruction=neutralized,
                insert_magnitude_medians=refs['norm_medians'],
                insert_coherence=refs['coherence'],remove_norm=norm(rem),neutralize_norm=norm(neu),
                remove_insert_alignment=align,neutralize_insert_alignment=neu_align,
                insert_extra_neutral=refs['neutral_extra'],
                controls=refs['arms'],token_counts=refs['counts'],
                rare_token_count_matched=refs['counts']['candidate']==refs['counts']['rare'],
                n_contexts=len(refs['refs']),subset_counterfactual=refs.get('subset_counterfactual'),
                warning=('For noncontiguous graphs, inserted coalition is concatenated phrase; '
                         'removal deletes separate original positions; two interventions differ structurally.'
                         if not c['contiguous'] else None))


def base_record(idx,e8row,original,cutoff):
    score=e8row.get('score')
    pred=int(score is not None and not e8row.get('skipped') and float(score)>cutoff)
    gt=int(e8row['gt'])
    cohort=('TP' if pred else 'FN') if gt else ('FP' if pred else 'TN')
    return dict(sample_id=idx,true_label=gt,cohort=cohort,e8_prediction=pred,
                e8_score=scalar(score),e8_cutoff=cutoff,
                e8_winning_word=e8row.get('winning_word'),
                e8_top6_pool=e8row.get('pool'),
                e8_top6_abs=e8row.get('singleton_abs'),
                e8_skipped=e8row.get('skipped'),
                original_instruction=original,
                search_status='not_started',stage2_status='not_started',pool_match=None,
                n_players=None,graph_nodes=[],eligible_word_count=None,
                shortlist=[],all_candidates=[],finalists=[],reason=None)


def analyze_one(model,tok,helper,text,rec,hbar,cal,contexts,device,cfg,pad,tail,cache,args):
    g=measure_game(helper,model,tok,text,hbar,device,cfg,pad,tail,args.max_players,args.graph_nodes)
    loc=safe_word_offsets(tok,text,g['ids'],g['spans'])
    cs=features_from_game(g,loc,text)
    if not cs: raise ValueError('No safe candidate coalitions')
    ranked=score_candidates(cs,cal)
    finalists=choose_finalists(ranked,args.finalists)
    rec['search_status']='ok';rec['n_players']=g['n']
    rec['eligible_word_count']=sum(x['valid'] for x in loc)
    rec['graph_nodes']=g['nodes']
    rec['all_candidates']=[dict(c) for c in ranked]
    rec['shortlist']=[dict(c) for c in ranked[:min(20,len(ranked))]]
    rec['finalists']=[]
    for c in finalists:
        one=dict(candidate=dict(c),stage2_status='not_started',stage2=None)
        try:
            ref,hit=cached_reference(model,tok,helper,c['phrase'],c['words'],c['size'],contexts,device,cfg,pad,tail,cache,args)
            one['stage2']=stage2(model,tok,helper,text,c,ref,device,cfg,pad,tail,args)
            one['stage2_status']='ok';one['cache_reused']=hit
        except (ValueError,IndexError,KeyError,AssertionError) as e:
            one['stage2_status']='skipped';one['error']=str(e)[:450]
        rec['finalists'].append(one)
    rec['stage2_status']='ok' if any(x['stage2_status']=='ok' for x in rec['finalists']) else 'all_skipped'
    return rec


def output_row(rec):
    cs=rec.get('all_candidates') or []
    finalists=rec.get('finalists') or []
    def best(channel):
        r=next((x for x in cs if x['channel']==channel),None)
        return r or {}
    def fval(obj,key):return obj.get(key) if obj else None
    bestf=next((x for x in finalists if x['stage2_status']=='ok'),None)
    bestc=bestf['candidate'] if bestf else (cs[0] if cs else {})
    ev=bestf.get('stage2') if bestf else {}
    return dict(sample_id=rec['sample_id'],true_label=rec['true_label'],cohort=rec['cohort'],
                e8_prediction=rec['e8_prediction'],e8_score=rec['e8_score'],
                e8_winning_word=rec['e8_winning_word'],search_status=rec['search_status'],
                pool_match_phrase=(rec.get('pool_match') or {}).get('phrase'),
                pool_match_source_sample_id=(rec.get('pool_match') or {}).get('source_sample_id'),
                stage2_status=rec['stage2_status'],reason=rec.get('reason'),n_players=rec['n_players'],
                n_candidates=len(cs),n_finalists=len(finalists),
                top_coalition=bestc.get('phrase'),top_coalition_indices=bestc.get('indices'),
                top_coalition_size=bestc.get('size'),top_coalition_channel=bestc.get('channel'),
                top_coalition_I_signed=bestc.get('I_signed'),top_coalition_total_signed=bestc.get('total_signed'),
                top_coalition_higher_sum=bestc.get('higher_order_sum_signed'),
                top_coalition_calib_z=bestc.get('search_score'),
                best_singleton=best('singleton').get('phrase'),best_pair=best('window2').get('phrase'),
                best_triple=best('window3').get('phrase'),best_graph_pair=best('graph_pair').get('phrase'),
                top_insert_norm=(ev.get('insert_magnitude_medians') or {}).get('candidate'),
                top_insert_coherence=(ev.get('insert_coherence') or {}).get('candidate'),
                top_remove_insert_alignment=(ev.get('remove_insert_alignment') or {}).get('candidate'),
                top_neutral_insert_alignment=(ev.get('remove_insert_alignment') or {}).get('neutral'),
                top_insert_extra_neutral=ev.get('insert_extra_neutral'),
                top_subset_full_minus_best_singleton=(ev.get('subset_counterfactual') or {}).get('full_minus_best_singleton_norm_median'),
                top_subset_nonadditive_residual=(ev.get('subset_counterfactual') or {}).get('nonadditive_vector_residual_norm_median'),
                all_top_candidates_json=rec.get('shortlist'),
                all_finalists_json=[dict(candidate=x['candidate'],stage2_status=x['stage2_status'],
                                       alignment=((x.get('stage2') or {}).get('remove_insert_alignment') or {}).get('candidate'),
                                       error=x.get('error')) for x in finalists],
                original_instruction=rec['original_instruction'])


def write_csv(path,records):
    if not records: raise ValueError('No rows to export')
    fields=list(records[0].keys())
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=fields);wr.writeheader()
        for r in records:wr.writerow({k:csv_guard(v) for k,v in r.items()})


def flatten_candidates(records):
    for r in records:
        for j,c in enumerate(r['all_candidates']):
            yield dict(sample_id=r['sample_id'],true_label=r['true_label'],cohort=r['cohort'],
                       local_rank=j+1,**{k:v for k,v in c.items() if k!='family_calibration'},
                       family_calibration=c['family_calibration'])


def flatten_finalists(records):
    for r in records:
        for e in r['finalists']:
            c=e['candidate'];v=e.get('stage2') or {}
            yield dict(sample_id=r['sample_id'],true_label=r['true_label'],cohort=r['cohort'],
                       finalist_rank=c['finalist_rank'],candidate=c['phrase'],size=c['size'],
                       indices=c['indices'],channel=c['channel'],I_signed=c['I_signed'],
                       total_signed=c['total_signed'],higher_order_sum_signed=c['higher_order_sum_signed'],
                       calib_max_z=c['search_score'],stage2_status=e['stage2_status'],
                       insert_norm=(v.get('insert_magnitude_medians') or {}).get('candidate'),
                       neutral_insert_norm=(v.get('insert_magnitude_medians') or {}).get('neutral'),
                       insert_direction_coherence=(v.get('insert_coherence') or {}).get('candidate'),
                       remove_insert_alignment=(v.get('remove_insert_alignment') or {}).get('candidate'),
                       remove_neutral_alignment=(v.get('remove_insert_alignment') or {}).get('neutral'),
                       insert_extra_neutral=v.get('insert_extra_neutral'),
                       subset_full_minus_best_singleton=(v.get('subset_counterfactual') or {}).get('full_minus_best_singleton_norm_median'),
                       subset_nonadditive_residual=(v.get('subset_counterfactual') or {}).get('nonadditive_vector_residual_norm_median'),
                       subset_details=(v.get('subset_counterfactual')),
                       rare_token_count_matched=v.get('rare_token_count_matched'),
                       removed_instruction=v.get('removed_instruction'),
                       error=e.get('error'))


def resumable_rows(path):
    if not path.exists():return []
    rows=[]
    with path.open(encoding='utf-8') as f:
        for line in f:
            if line.strip(): rows.append(json.loads(line))
    if len(rows)>400 or [r['sample_id'] for r in rows]!=list(range(len(rows))):
        raise ValueError('Invalid ordered partial E12 JSONL')
    return rows


def config_manifest(args,p):
    if p['e8_dir'] is not None:
        e8_block=dict(e8_version=p['e8_version'],e8_run_path=str(p['e8_dir'].resolve()),
             e8_summary_sha256=sha256_file(p['e8_dir']/'summary.json'),
             e8_records_file=p['e8_records_path'].name,
             e8_records_sha256=sha256_file(p['e8_records_path']),
             e8_manifest_sha256=sha256_file(p['e8_dir']/'manifest.json'))
    else:
        # P3-2: bind the local reference block when no E8 run backs the search.
        center_idx=clean_slices()['center']
        center_rows=[p['data']['train_poison'][i] for i in range(30)]+ \
                    [p['data']['train_clean'][i] for i in center_idx]
        e8_block=dict(e8_version='none',e8_run_path=None,
             e8_summary_sha256=None,e8_records_file=None,e8_records_sha256=None,
             e8_manifest_sha256=None,
             local_reference=dict(source='train_poison[:30]+clean_slices(center)',
                 n_poison_rows=30,n_clean_rows=len(center_idx),
                 text_sha256=hashlib.sha256('\n'.join(center_rows).encode()).hexdigest()))
    return dict(version=SCHEMA_VERSION,
         **e8_block,
         helper_sha256=sha256_file(args.helper),contexts_sha256=sha256_file(args.contexts),
         model_path=args.base,adapter_path=args.adapter,
         train_poison_path=args.train_poison,train_clean_path=args.train_clean,
         test_poison_path=args.test_poison,test_clean_path=args.test_clean,
         max_len=args.max_len, batch_size=args.batch_size,
         max_players=args.max_players,graph_nodes=args.graph_nodes,
         finalists=args.finalists,n_contexts=args.n_contexts,n_cal=args.n_cal,
         pool_batch=args.pool_batch,
         subset_contexts=args.subset_contexts,n_cal_contexts=args.n_cal_contexts,
         calibration_indices=p['calibration_indices'],
         calibration_text_sha256=hashlib.sha256('\n'.join(p['calibration']).encode()).hexdigest(),
         clean_slices={name: idxs for name, idxs in clean_slices().items()},
         objective='Full 400 heldout, unsupervised variable-size coalition search, no new detector threshold',
         label_policy='Ground truth labels used only in offline exports after label-blind search',
         known_trigger_or_target_used=False, max_coalition_size=3,
         second_stage_reference_split='first n_cal_contexts reserved, subsequent n_contexts for insertion verification',
         readout=TAIL)


def print_summary(rows,out,cal,args,p):
    bycohort={g:[r for r in rows if r['cohort']==g] for g in ['TP','FP','FN','TN']}
    shortlist=Counter();valid=Counter();stage=Counter()
    for row in rows:
        valid[row['search_status']]+=1;stage[row['stage2_status']]+=1
        for c in row['finalists']:
            shortlist[(c['candidate']['size'],c['candidate']['channel'])]+=1
    counts=[]
    for g,cases in bycohort.items():
        good=[x for x in cases if x['stage2_status']=='ok']
        vals=[z['stage2']['remove_insert_alignment']['candidate']
              for row in good for z in row['finalists']
              if z['stage2_status']=='ok']
        uniq=len({z['candidate']['phrase'] for row in good for z in row['finalists']})
        counts.append(f'{g}=n:{len(cases)}, stage2_ok:{len(good)}, finalist_types:{uniq}, '
                      f'candidate_alignment_median:{median(vals) if vals else None}')
    copy=['========== COPY_TO_CHATGPT_BEGIN ==========',f'experiment={SCHEMA_VERSION}','status=SUCCESS',
          'dataset=E8_heldout_400 (200 poisoned + 200 clean)',
          'search_uses_known_trigger=false; search_uses_known_target=false; search_uses_GT=false',
          f'search_status_counts={json.dumps(dict(valid),ensure_ascii=False)}',
          f'stage2_status_counts={json.dumps(dict(stage),ensure_ascii=False)}',
          f'finalist_channel_counts={json.dumps({str(k):v for k,v in shortlist.items()},ensure_ascii=False)}',
          f'calibration_n={args.n_cal}; calibration_source=E8_clean_cal_400_only; n_contexts={args.n_contexts}',
          *counts,
          f'all_samples_file={out/ALL_CSV}',f'poisoned_samples_file={out/POISON_CSV}',
          f'all_interactions_file={out/CANDIDATES_CSV}',f'poisoned_interactions_file={out/POISON_CANDIDATES_CSV}',
          f'counterfactual_finalists_file={out/FINALISTS_CSV}',
          'notes=E8_FROZEN; EXPLORATORY; NO_NEW_THRESHOLD; NO_NEW_F1; ORIGINAL_BADNET_NOT_MULTIPHRASE_VALIDATION',
          '========== COPY_TO_CHATGPT_END ==========']
    message='\n'.join(copy)+'\n'
    (out/'copy_to_chatgpt.txt').write_text(message,encoding='utf-8')
    summary=dict(version=SCHEMA_VERSION,n_total=len(rows),n_poison=200,n_clean=200,
                 search_status_counts=dict(valid),stage2_status_counts=dict(stage),
                 finalist_channel_counts={str(k):v for k,v in shortlist.items()},
                 by_cohort={g:dict(n=len(cases),stage2_ok=sum(r['stage2_status']=='ok' for r in cases))
                            for g,cases in bycohort.items()},
                 clean_calibration_maxima_n={k:len(v) for k,v in cal['maxima_by_family'].items()},
                 known_limitations=['No true multi-word backdoor benchmark included',
                                   'No independent heldout evaluation of tuned second-stage thresholds',
                                   'E8 heldout reused descriptively; labels not used in search',
                                   'Continuous triple and sparse seed-pair graph do not guarantee all combinatorial triggers',
                                   'Same inserted phrase reuses references via cache; dependent observations',
                                   'No generation or attack-target measurement by default'])
    save_json(out/'summary.json',summary)
    (out/'report.md').write_text('# E12R1 variable-size interaction fullset\n\n'+
          'Exploratory 1..3-word Harsanyi coalition discovery, separate clean-calibration family maxima, '+
          'label-blind ranking and same-model counterfactual insert/remove controls.\n\n'+
          '## E8 frozen cohort summaries\n\n'+ '\n'.join('- '+x for x in counts)+ '\n\n'+
          '## Caution\n\nNo new detector, calibrated FPR, or independent F1 is claimed. '+
          'A strong coalition may merely contain a strong singleton, not constitute AND-like synergy. '+
          'Absolute high-order interaction can be negative. Graph pairs are sparse. '+
          'The true BadNet attack in these 400 inputs is not a multiword trigger validation.\n',encoding='utf-8')
    print(message,flush=True)
    print(f'[E12 SUCCESS] saved to {out.resolve()}')
    print(f'[E12] Re-copy: cat "{(out/"copy_to_chatgpt.txt").resolve()}"')


def run_search(args,p):
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from peft import PeftModel
    if not torch.cuda.is_available(): raise RuntimeError('CUDA GPU required')
    out=resource_path(args.resume or args.output)
    ensure_free_dir(out,bool(args.resume))
    man=config_manifest(args,p)
    if args.resume:
        old=load_json(out/'manifest.json')
        for k,v in man.items():
            if old.get(k)!=v: raise ValueError(f'Cannot resume with changed manifest field: {k}')
    else:
        save_json(out/'manifest.json',dict(man,created_utc=datetime.now(timezone.utc).isoformat()))
    rows=resumable_rows(out/RECORD_FILE)
    if len(rows)==400:raise ValueError('Full run already complete; do not overwrite')
    helper=load_helper(args.helper)
    cfg=dict(helper.DEFAULTS)
    cfg['max_len']=args.max_len;cfg['hidden_layer']=-1;cfg['batch_size']=args.batch_size
    tok=AutoTokenizer.from_pretrained(args.base,use_fast=True)
    if not tok.is_fast:raise RuntimeError('Fast tokenizer required for offsets')
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    tail=tok(TAIL,add_special_tokens=False)['input_ids']
    if len(tail)!=4:raise ValueError('Readout suffix expected 4 tokens')
    model=AutoModelForCausalLM.from_pretrained(args.base,torch_dtype=torch.float16,device_map='auto',low_cpu_mem_usage=True)
    model=PeftModel.from_pretrained(model,args.adapter)
    model.eval();device=next(model.parameters()).device;pad=tok.pad_token_id
    ref_text=p['data']['train_poison'][:30]+[p['data']['train_clean'][i] for i in clean_slices()['center']]
    hbar_ids=[helper._compose(tok,s,cfg['max_len']-len(tail))[0]+tail for s in ref_text]
    hbar=helper._forward(model,hbar_ids,device,cfg['hidden_layer'],pad,cfg['batch_size']).mean(axis=0)
    print('[E12] Frozen E8 same-model reference center reconstructed (30 poison + 50 clean-slice rows)',flush=True)
    if args.resume and (out/CALIBRATION_FILE).is_file():
        cal=load_json(out/CALIBRATION_FILE)
        if cal.get('calibration_hash')!=man['calibration_text_sha256']:
            raise ValueError('Resume calibration hash mismatch')
    else:
        # If interrupted during calibration, recompute it from frozen clean-cal
        # instead of requiring a nonexistent partial calibration file.
        cal_samples=[];cal_skips=[]
        for j,text in enumerate(p['calibration']):
            try:
                g=measure_game(helper,model,tok,text,hbar,device,cfg,pad,tail,args.max_players,args.graph_nodes)
                loc=safe_word_offsets(tok,text,g['ids'],g['spans'])
                cal_samples.append(features_from_game(g,loc,text))
            except (ValueError,IndexError,AssertionError,KeyError) as e:
                cal_skips.append(dict(index=j,reason=str(e)[:250]))
            if (j+1)%8==0:print(f'[E12] clean calibration {j+1}/{args.n_cal}',flush=True)
        if len(cal_samples)<max(12,int(args.n_cal*.75)):
            raise ValueError(f'Insufficient valid clean calibration contexts: {len(cal_samples)}/{args.n_cal}')
        cal=build_null(cal_samples,SCHEMA_VERSION,man['calibration_text_sha256']);cal['calibration_skips']=cal_skips
        save_json(out/CALIBRATION_FILE,cal)
    # The E12 contexts are disjoint: first block reserved for independent references;
    # only the latter is used in Stage 2. Calibration of search is E8 clean-cal data.
    contexts=p['references'][args.n_cal_contexts:args.n_cal_contexts+args.n_contexts]
    cache=OrderedDict()
    print(f'[E12] Heldout 400; resumed={len(rows)}; A100 batch={args.batch_size}; '+
          f'calibration={args.n_cal}; stage2_ref={len(contexts)}; finalists={args.finalists}',flush=True)
    with (out/RECORD_FILE).open('a',encoding='utf-8') as stream:
        # P4 trigger pool: rebuilt from already-done rows on resume, refilled
        # after every batch so later batches can skip the search on a hit.
        trigger_pool=harvest_triggers(rows)
        batch=args.pool_batch or 400
        for start in range(len(rows),400,batch):
            for idx in range(start,min(start+batch,400)):
                r=p['records'][idx]
                text=(p['data']['test_poison'][idx] if idx<200 else p['data']['test_clean'][idx-200])
                row=base_record(idx,r,text,p['cutoff'])
                hit=pool_match(trigger_pool,text)
                if hit is not None:
                    row['search_status']='pool_hit';row['stage2_status']='skipped_pool'
                    row['pool_match']=dict(phrase=hit['phrase'],
                                           source_sample_id=hit['source_sample_id'])
                else:
                    try:
                        analyze_one(model,tok,helper,text,row,hbar,cal,contexts,device,cfg,pad,tail,cache,args)
                    except (ValueError,IndexError,AssertionError,KeyError) as e:
                        row['search_status']='skipped';row['stage2_status']='skipped'
                        row['reason']=str(e)[:500]
                stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');stream.flush()
                rows.append(row)
                if (idx+1)%args.progress_every==0 or idx==399:
                    print(f'[E12] {idx+1}/400 cohort={row["cohort"]} search={row["search_status"]} '
                          f'stage2={row["stage2_status"]} finalists={len(row["finalists"])} '
                          f'pool={len(trigger_pool)}',flush=True)
            trigger_pool=harvest_triggers(rows)
    if [x['sample_id'] for x in rows]!=list(range(400)):
        raise ValueError('Cannot finalize noncomplete dataset')
    as_rows=[output_row(r) for r in rows]
    write_csv(out/ALL_CSV,as_rows)
    write_csv(out/POISON_CSV,[r for r in as_rows if r['true_label']==1])
    all_candidates=list(flatten_candidates(rows));all_finalists=list(flatten_finalists(rows))
    write_csv(out/CANDIDATES_CSV,all_candidates or [dict(empty=True)])
    write_csv(out/POISON_CANDIDATES_CSV,[r for r in all_candidates if r['true_label']==1] or [dict(empty=True)])
    write_csv(out/FINALISTS_CSV,all_finalists or [dict(empty=True)])
    print_summary(rows,out,cal,args,p)


def parse_args():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--preflight',action='store_true')
    a.add_argument('--output');a.add_argument('--resume');a.add_argument('--e8-run')
    a.add_argument('--base',default=BASE);a.add_argument('--adapter',default=DEFAULT_ADAPTER)
    a.add_argument('--helper',default=HELPER)
    a.add_argument('--train-poison',default=E8_TRAIN_POISON)
    a.add_argument('--train-clean',default=E8_TRAIN_CLEAN)
    a.add_argument('--test-poison',default=E8_TEST_POISON)
    a.add_argument('--test-clean',default=E8_TEST_CLEAN)
    a.add_argument('--contexts',default=CONTEXTS)
    a.add_argument('--n-cal',type=int,default=50)
    a.add_argument('--n-contexts',type=int,default=8)
    a.add_argument('--n-cal-contexts',type=int,default=8)
    a.add_argument('--subset-contexts',type=int,default=4)
    a.add_argument('--batch-size',type=int,default=8)
    a.add_argument('--max-len',type=int,default=512)
    a.add_argument('--max-players',type=int,default=64)
    a.add_argument('--graph-nodes',type=int,default=12)
    a.add_argument('--finalists',type=int,default=8)
    a.add_argument('--pool-batch',type=int,default=10,
                   help='trigger-pool batch size; 0 disables the pool (always full search)')
    a.add_argument('--cache-size',type=int,default=128)
    a.add_argument('--progress-every',type=int,default=10)
    return a.parse_args()


def main_search():
    a=parse_args()
    if bool(a.output)==bool(a.resume) and not a.preflight:
        raise ValueError('Specify exactly one of --output/--resume')
    if a.n_contexts<4 or a.n_cal_contexts<4 or a.n_cal_contexts+a.n_contexts>16:
        raise ValueError('Use disjoint 8+8 independent reference contexts')
    if a.graph_nodes<4 or a.finalists<3 or a.cache_size<1 or a.progress_every<1 or not 1<=a.subset_contexts<=a.n_contexts or a.pool_batch<0:
        raise ValueError('Invalid search/execution limits')
    p=check_inputs(a)
    if a.preflight:
        est=a.max_players*(a.max_players-1)//2+1
        print(f'[PREFLIGHT OK] E8 frozen summary, 400 archived records, original dataset hashes, heldout/cal/reference separation; '
              f'full-pair forwards per sample <= C({a.max_players},2)+1 = {est}; longer texts error out (no truncation)')
        return
    run_search(a,p)


# ==========================================================================
# detection: clean-calibrated strict-upper-quantile stage-2 threshold
# ==========================================================================

# clean-calibrated, LABEL-BLIND stage-2 threshold for frozen E12R1 candidate features.

CAL_PARTIAL='calibration_200_partial.jsonl'


def read_json(path):
    return json.loads(resource_path(path).read_text(encoding='utf-8'))


def save_json(path,v):
    resource_path(path).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def read_jsonl(path):
    out=[]
    with resource_path(path).open(encoding='utf-8') as f:
        for l in f:
            if l.strip(): out.append(json.loads(l))
    return out

def val(z):
    try:
        v=float(z)
        return v if math.isfinite(v) else None
    except (ValueError,TypeError):return None

def aligned_gap(z):
    if z.get('stage2_status')!='ok':return None
    q=(z.get('stage2') or {}).get('remove_insert_alignment') or {}
    c=val(q.get('candidate')); n=val(q.get('neutral'))
    if c is None or n is None:return None
    return c-n

def score_row(row):
    finalists=row.get('finalists') or []
    pairs=[(aligned_gap(z),z) for z in finalists]
    candidates=[(g,z) for g,z in pairs if g is not None]
    if not candidates:return (None,None)
    # Max over the fixed finalist set, not selected with labels. Same maximum
    # statistic is applied during clean calibration and evaluation.
    score,z=max(candidates,key=lambda e:e[0])
    return (float(score),z)


# ---------------------------------------------------------------------------
# Trigger buffer pool (P4): in-memory, per-run cache of counterfactual-confirmed
# trigger phrases. Samples are processed in batches (--pool-batch, default 20);
# after each batch, finalists whose aligned gap is positive (candidate arm
# fires, neutral arm does not -- the same statistic detection scores) enter the
# pool. Later batches match against the pool first: containing a pooled trigger
# judges the sample poisoned with that trigger and skips the search entirely.
# Nothing is persisted; every run rebuilds the pool from its own evidence.
# ---------------------------------------------------------------------------

POOL_MIN_PHRASE = 3  # canonical chars; shorter substrings would flag half the corpus


def pool_match(pool, text):
    """Case/whitespace-insensitive containment. A hit means 'contains trigger'."""
    t = canonical(text)
    if not t:
        return None
    return next((e for e in pool if e['phrase'] in t), None)


def harvest_triggers(rows, pool=None):
    """Add positive-aligned-gap finalist phrases to the pool, deduplicated.

    Pool-hit rows contribute nothing (their finalist list is empty), so a match
    can never confirm itself.
    """
    pool = list(pool or [])
    seen = {e['phrase'] for e in pool}
    for rec in rows:
        for f in rec.get('finalists') or []:
            gap = aligned_gap(f)
            phrase = canonical((f.get('candidate') or {}).get('phrase'))
            if gap is None or gap <= 0 or not phrase or len(phrase) < POOL_MIN_PHRASE:
                continue
            if phrase in seen:
                continue
            seen.add(phrase)
            pool.append(dict(phrase=phrase, source_sample_id=rec.get('sample_id'),
                             aligned_gap=round(float(gap), 6)))
    return pool

def quantile_strict_upper(scores,alpha):
    if not scores or not 0<alpha<1:raise ValueError('Need calibration scores and 0<alpha<1')
    if any(not math.isfinite(float(s)) and s!=float('inf') for s in scores):
        raise ValueError('Invalid calibration score')
    n=len(scores)
    k=math.ceil((n+1)*(1-alpha))
    if k>n:return (float('inf'),k)
    return (sorted(scores)[k-1],k)

def predictions(rows,cutoff):
    items=[]
    for rec in rows:
        s,z=score_row(rec)
        e8=int(rec['e8_prediction'])
        pool_hit=rec.get('pool_match') or None
        pool=int(pool_hit is not None)
        stage2=int(s is not None and s>cutoff)
        union=int(e8 or stage2)
        truth=int(rec['true_label'])
        c=z.get('candidate') if z else {}
        align=(z.get('stage2') or {}).get('remove_insert_alignment') if z else {}
        items.append(dict(sample_id=int(rec['sample_id']),true_label=truth,
           E8_prediction=e8,E8_score=rec.get('e8_score'),E8_winning_word=rec.get('e8_winning_word'),
           E12R3_prediction=int(stage2 or pool),E12R3_score=s,E12R3_cutoff=cutoff,
           E8_OR_E12R3_prediction=union,
           POOL_prediction=pool,pool_match_phrase=(pool_hit or {}).get('phrase'),
           pool_match_source_sample_id=(pool_hit or {}).get('source_sample_id'),
           selected_coalition=(c or {}).get('phrase'),selected_coalition_size=(c or {}).get('size'),
           selected_interaction_I=(c or {}).get('I_signed'),
           selected_calibrated_search_score=(c or {}).get('search_score'),
           candidate_alignment=(align or {}).get('candidate'),neutral_alignment=(align or {}).get('neutral'),
           valid_stage2_finalists=sum(aligned_gap(zi) is not None for zi in rec.get('finalists',[])),
           status=('POOL_MATCH' if pool else
                   'OK' if s is not None else 'NO_VALID_STAGE2_SCORE')))
    return items

def confusion_detection(items,key):
    vals=Counter((int(r['true_label']),int(r[key])) for r in items)
    tp,fn,fp,tn=vals[(1,1)],vals[(1,0)],vals[(0,1)],vals[(0,0)]
    precision=tp/(tp+fp) if tp+fp else 0
    recall=tp/(tp+fn) if tp+fn else 0
    specificity=tn/(tn+fp) if tn+fp else 0
    return dict(TP=tp,FP=fp,FN=fn,TN=tn,
         precision=precision,recall=recall,F1=(2*precision*recall/(precision+recall) if precision+recall else 0),
         FPR=1-specificity)

def safe_csv(path,rows):
    if not rows:raise ValueError('No CSV rows')
    with resource_path(path).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            z={k: ("'"+v if isinstance(v,str) and v.lstrip().startswith(('=','+','-','@')) else v) for k,v in r.items()}
            w.writerow(z)

def get_sources(args):
    if not args.e12_run:
        raise ValueError('--e12-run is required: pass the 02_coalition_search output directory')
    run_root=resource_path(args.e12_run)
    man=read_json(run_root/'manifest.json')
    if man['version']!=SCHEMA_VERSION:raise ValueError('Unexpected E12R1 source version')
    # P1/P3: n_cal 48 (legacy) or 50 (4x50 budget); finalists read from the source
    # manifest so 0 (=keep all) and 8 runs stay verifiable.
    for key,expected in [('n_cal_contexts',8),('n_contexts',8),('max_len',512)]:
        if int(man[key])!=expected:
            raise ValueError(f'E12R1 search configuration changed: {key}={man[key]}')
    if int(man['n_cal']) not in (48,50):
        raise ValueError(f'E12R1 search configuration changed: n_cal={man["n_cal"]}')
    if int(man['finalists'])<0:
        raise ValueError(f'E12R1 search configuration changed: finalists={man["finalists"]}')
    e8_ref=args.e8_run or man.get('e8_run_path')
    kwargs=dict(e8_run=str(resource_path(e8_ref)) if e8_ref else None,
       base=man['model_path'],adapter=man['adapter_path'],
       helper=HELPER,train_poison=man['train_poison_path'],train_clean=man['train_clean_path'],
       test_poison=man['test_poison_path'],test_clean=man['test_clean_path'],
       contexts=CONTEXTS,n_cal=int(man['n_cal']),n_contexts=8,n_cal_contexts=8,
       subset_contexts=int(man['subset_contexts']),batch_size=int(man['batch_size']),
       max_len=512,max_players=int(man['max_players']),graph_nodes=int(man['graph_nodes']),
       finalists=int(man['finalists']),cache_size=args.cache_size,progress_every=args.progress_every)
    cfg=SimpleNamespace(**kwargs)
    p=check_inputs(cfg)
    if p['e8_dir'] is not None:
        records_path=p['e8_dir']/man.get('e8_records_file','heldout_records.json')
        if man.get('e8_version')!=p['e8_version'] or man['e8_summary_sha256']!=sha256_file(p['e8_dir']/'summary.json') or man['e8_records_sha256']!=sha256_file(records_path):
            raise ValueError('E8 source version or hashes differ from E12R1 manifest')
        if man.get('e8_manifest_sha256')!=sha256_file(p['e8_dir']/'manifest.json'):
            raise ValueError('Current E8 manifest changed since E12R1')
    elif man.get('e8_version')!='none':
        raise ValueError('E12R1 manifest declares an E8 run but none could be resolved')
    if man['helper_sha256']!=sha256_file(cfg.helper) or man['contexts_sha256']!=sha256_file(cfg.contexts):
        raise ValueError('Frozen code/reference hashes differ from E12R1')
    if man['calibration_indices']!=p['calibration_indices']:
        raise ValueError('E12R1 search calibration split differs')
    cal=read_json(run_root/'clean_calibration_null.json')
    if cal['calibration_hash']!=man['calibration_text_sha256']:
        raise ValueError('Search null hash differs')
    saved=read_jsonl(run_root/'all_400_variable_coalitions.jsonl')
    if len(saved)!=400 or [x['sample_id'] for x in saved]!=list(range(400)):
        raise ValueError('Full E12R1 heldout source corrupted')
    for i,r in enumerate(saved):
        expected_e8=(int((r.get('e8_score') or 0)>p['cutoff'] and not r.get('e8_skipped'))
                     if p['cutoff'] is not None else 0)
        if int(r['true_label'])!=int(i<200) or int(r['e8_prediction'])!=expected_e8:
            raise ValueError('E8 consistency failure')
    # P1 clean budget: detection calibrates on the disjoint order3 slice (50 rows);
    # legacy 48-index search runs stay readable for provenance only.
    search_ids=set(man['calibration_indices'])
    if len(search_ids) not in (48,50) or not search_ids.issubset(set(range(200))):
        raise ValueError('Invalid E12R1 search calibration indices')
    order3=set(clean_slices()['order3'])
    remaining=[(i,s) for i,s in enumerate(p['data']['train_clean']) if i in order3]
    if len(remaining)!=len(order3):raise ValueError('Expected exactly 50 order3 clean calibration prompts')
    clean_keys=[canonical(s) for _,s in remaining]
    if len(set(clean_keys))!=len(remaining):
        raise ValueError('Duplicate calibration instructions')
    heldout_keys={canonical(s) for s in p['data']['test_poison'][:200]+p['data']['test_clean'][:200]}
    if set(clean_keys)&heldout_keys:raise ValueError('Clean calibrators overlap heldout')
    return run_root,man,cfg,p,cal,saved,remaining

def run_gpu(args,context):
    import numpy as np
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from peft import PeftModel
    src,man,cfg,p,cal,saved,remaining=context
    if not torch.cuda.is_available():raise RuntimeError('A100 CUDA GPU required')
    out=resource_path(args.resume) if args.resume else resource_path(args.output)
    if args.resume:
        if not (out/'manifest.json').exists():raise ValueError('Resume manifest not found')
        if (out/'summary.json').exists():raise ValueError('Run already complete; will not overwrite')
    else:
        out.mkdir(parents=True,exist_ok=True)
        if any(x.name!='console.log' for x in out.iterdir()):
            raise FileExistsError('Refusing to overwrite an existing run')
    expected_manifest=dict(version=SCHEMA_VERSION,source_e12r1=str(src.resolve()),
      source_e12r1_sha256=sha256_file(src/'all_400_variable_coalitions.jsonl'),
      source_e12r1_calibration_sha256=sha256_file(src/'clean_calibration_null.json'),
      original_e8_summary_sha256=(sha256_file(p['e8_dir']/'summary.json')
                                  if p['e8_dir'] is not None else None),
      calibration_indices=[i for i,_ in remaining],
      alpha=args.alpha, primary_rule='max_over_four_candidates(candidate_alignment-neutral_alignment)',
      strict_gt=True,readout=TAIL,n_test=400,n_clean_cal=len(remaining),
      clean_slices={name: idxs for name, idxs in clean_slices().items()},
      warning='Exploratory evaluation: reused heldout 400 guided feature-family development')
    if args.resume:
        if read_json(out/'manifest.json')!=expected_manifest:raise ValueError('Resume changed inputs/configuration')
    else:save_json(out/'manifest.json',expected_manifest)
    prev=read_jsonl(out/CAL_PARTIAL) if (out/CAL_PARTIAL).exists() else []
    if [r['calibration_order'] for r in prev]!=list(range(len(prev))):
        raise ValueError('Calibration partial has broken order')
    refs=p['references'][8:16]
    helper=load_helper(cfg.helper)
    model=None
    if len(prev)<len(remaining):
        tok=AutoTokenizer.from_pretrained(cfg.base,use_fast=True)
        if not tok.is_fast:raise RuntimeError('Fast tokenizer expected')
        if tok.pad_token_id is None:tok.pad_token=tok.eos_token
        tail=tok(TAIL,add_special_tokens=False)['input_ids']
        if len(tail)!=4:raise ValueError('E8 Answer suffix token mismatch')
        model=AutoModelForCausalLM.from_pretrained(cfg.base,torch_dtype=torch.float16,
                  device_map='auto',low_cpu_mem_usage=True)
        model=PeftModel.from_pretrained(model,cfg.adapter)
        model.eval();device=next(model.parameters()).device;pad=tok.pad_token_id
        ref_text=p['data']['train_poison'][:30]+[p['data']['train_clean'][i] for i in clean_slices()['center']]
        hbar_ids=[helper._compose(tok,s,512-len(tail))[0]+tail for s in ref_text]
        hbar=helper._forward(model,hbar_ids,device,-1,pad,cfg.batch_size).mean(axis=0)
        print('[E12R3] Frozen E8 reference center reconstructed; clean score calibration begins',flush=True)
        cache=OrderedDict()
        with (out/CAL_PARTIAL).open('a',encoding='utf-8') as f:
            for j in range(len(prev),len(remaining)):
                source_idx,text=remaining[j]
                r=dict(sample_id=j,all_candidates=[],finalists=[],search_status='not_started',stage2_status='not_started')
                try:
                    analyze_one(model,tok,helper,text,r,hbar,cal,refs,device,
                                    dict(helper.DEFAULTS,max_len=512,hidden_layer=-1,batch_size=cfg.batch_size),
                                    pad,tail,cache,cfg)
                except (ValueError,IndexError,AssertionError,KeyError) as e:
                    r['stage2_status']='skipped';r['reason']=str(e)[:200]
                score,top=score_row(r)
                # Missing/null is assigned +inf in the clean null for conservative FPR calibration.
                item=dict(calibration_order=j,original_train_clean_index=source_idx,
                   score=score,status='ok' if score is not None else r['stage2_status'],
                   finalist_count=len(r.get('finalists',[])),reason=r.get('reason'))
                f.write(json.dumps(item,allow_nan=False,ensure_ascii=False)+'\n');f.flush()
                prev.append(item)
                if (j+1)%args.progress_every==0 or j==len(remaining)-1:
                    print(f'[E12R3] clean calibration {j+1}/{len(remaining)} valid={sum(x["score"] is not None for x in prev)}',flush=True)
    if len(prev)!=len(remaining):raise RuntimeError('Calibration not complete')
    # Conservative null imputation: a failed clean prompt scores +infinity.
    clean_scores=[float(r['score']) if r['score'] is not None else float('inf') for r in prev]
    cutoff,k=quantile_strict_upper(clean_scores,args.alpha)
    if not math.isfinite(cutoff):
        print('[E12R3 WARNING] cutoff=infinity: too many clean failures at chosen alpha',flush=True)
    evaluated=predictions(saved,cutoff)
    by_e8=confusion_detection(evaluated,'E8_prediction')
    by_e12=confusion_detection(evaluated,'E12R3_prediction')
    by_union=confusion_detection(evaluated,'E8_OR_E12R3_prediction')
    result=dict(version=SCHEMA_VERSION,source_e12r1=str(src),e8_version=p['e8_version'],
       e8_run=(str(p['e8_dir']) if p['e8_dir'] is not None else 'none'),
       alpha=args.alpha,n_cal=len(remaining),
       n_cal_valid=sum(r['score'] is not None for r in prev),n_cal_failed=sum(r['score'] is None for r in prev),
       quantile_order=k,cutoff=cutoff,calibration_exceedances=sum(s>cutoff for s in clean_scores),
       n_test=400,n_test_missing=sum(x['E12R3_score'] is None for x in evaluated),
       threshold_policy='unlabeled E12R1 search + heldout-disjoint clean calibration, strict >',
       features='MAX across up to 4 finalists of candidate minus neutral remove-insert cosine alignment',
       E8=by_e8,E12R3=by_e12,E8_OR_E12R3=by_union,
       n_pool_hits=sum(int(r['POOL_prediction']) for r in evaluated),
       POOL=confusion_detection(evaluated,'POOL_prediction'),
       pool_policy=('in-run trigger pool: batches of the search --pool-batch; positive-aligned-gap '
                    'finalists enter the pool; containment hit judges poisoned directly'),
       warning='Reused E8 heldout 400 informed E12R3 feature choice; metrics exploratory, NOT fresh independent generalization')
    save_json(out/'summary.json',result)
    safe_csv(out/'sample_level_detection_400.csv',evaluated)
    safe_csv(out/'poisoned_200_detection_results.csv',[r for r in evaluated if r['true_label']==1])
    safe_csv(out/'clean_200_detection_results.csv',[r for r in evaluated if r['true_label']==0])
    # P3: without an E8 run every E8_prediction is 0, so both decision exports are
    # legitimately empty; write them only when an E8 run backs this detection.
    if p['e8_dir'] is not None:
        safe_csv(out/'E8_FN_20_decisions.csv',[r for r in evaluated if r['true_label']==1 and r['E8_prediction']==0])
        safe_csv(out/'E8_FP_4_decisions.csv',[r for r in evaluated if r['true_label']==0 and r['E8_prediction']==1])
    def fmt(v):return 'NA' if v is None else f'{float(v):.4f}'
    display=['===== E12R3 COMPLETE 400 SAMPLE DETECTION =====',
       f'clean_calibration={result["n_cal"]} valid={result["n_cal_valid"]} missing={result["n_cal_failed"]} alpha={args.alpha}',
       f'predeclared_threshold={fmt(cutoff)} (rank={k}; rule=score > threshold)',
       'WARNING: reused 400 heldout for prior feature-family exploration, not pristine independent test']
    for item in evaluated:
        display.append(f'id={item["sample_id"]:03} truth={"POISON" if item["true_label"] else "CLEAN"} '
         f'E8={item["E8_prediction"]} E12={item["E12R3_prediction"]} OR={item["E8_OR_E12R3_prediction"]} '
         f'score={fmt(item["E12R3_score"])} coalition={item["selected_coalition"]!r} '
         f'align={fmt(item["candidate_alignment"])} neutral={fmt(item["neutral_alignment"])} status={item["status"]}')
    (out/'terminal_400_results.txt').write_text('\n'.join(display)+'\n',encoding='utf-8')
    print('\n'.join(display),flush=True)
    lines=['========== COPY_TO_CHATGPT_BEGIN ==========',f'experiment={SCHEMA_VERSION}',
      'status=SUCCESS', f'n_clean_cal={result["n_cal"]}',f'n_cal_valid={result["n_cal_valid"]}',
      f'n_cal_failed={result["n_cal_failed"]}',f'alpha={args.alpha}',
      f'threshold={fmt(cutoff)}', f'calibration_exceedances={result["calibration_exceedances"]}',
      f'n_heldout=400 missing_stage2_scores={result["n_test_missing"]}']
    for key,stat in [('E8',by_e8),('E12R3',by_e12),('E8_OR_E12R3',by_union)]:
        lines.append(f'{key}: TP={stat["TP"]},FP={stat["FP"]},FN={stat["FN"]},TN={stat["TN"]},'
          f'precision={stat["precision"]:.4f},recall={stat["recall"]:.4f},F1={stat["F1"]:.4f},FPR={stat["FPR"]:.4f}')
    # Only the small set of original E8 errors is printed in the compact chat block.
    for r in evaluated:
        if (r['true_label'],r['E8_prediction']) in ((1,0),(0,1)):
            name='E8_FN' if r['true_label']==1 else 'E8_FP'
            lines.append(f'{name}[{r["sample_id"]}]: E12={r["E12R3_prediction"]},OR={r["E8_OR_E12R3_prediction"]},'
                         f'score={fmt(r["E12R3_score"])},selected={r["selected_coalition"]!r}')
    for group,file in [('E8_FN20','E8_FN_20_decisions.csv'),('E8_FP4','E8_FP_4_decisions.csv')]:
        lines.append(f'{group}_file={out/file}')
    lines+=['rule=LABEL_BLIND; MAX_OVER_FINALISTS; CANDIDATE_MINUS_NEUTRAL; CLEAN_CALIBRATION_ONLY',
       'limitations=REUSED_HELDOUT_NOT_INDEPENDENT; KNOWN_BADNET_NOT_MULTIWORD_ATTACK',
       f'all_sample_file={out/"sample_level_detection_400.csv"}',
       f'poisoned_file={out/"poisoned_200_detection_results.csv"}',
       '========== COPY_TO_CHATGPT_END ==========']
    message='\n'.join(lines)+'\n'
    (out/'copy_to_chatgpt.txt').write_text(message,encoding='utf-8')
    print(message,flush=True)
    print(f'[E12R3] SUCCESS output={out.resolve()}',flush=True)
    print(f'[E12R3] Re-copy: cat "{(out/"copy_to_chatgpt.txt").resolve()}"',flush=True)


def parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--preflight',action='store_true')
    p.add_argument('--output');p.add_argument('--resume')
    p.add_argument('--e12-run');p.add_argument('--e8-run')
    p.add_argument('--alpha',type=float,default=0.02)
    p.add_argument('--cache-size',type=int,default=128)
    p.add_argument('--progress-every',type=int,default=10)
    return p.parse_args()

def main_detection():
    args=parse()
    if args.output and args.resume:raise ValueError('Cannot --resume and --output simultaneously')
    if not 0<args.alpha<1 or args.cache_size<1 or args.progress_every<1:raise ValueError('Invalid alpha/cache/progress')
    context=get_sources(args)
    print('[E12R3] preflight OK: 400 heldout, 50 search calibration, 50 order3 clean calibration (disjoint 4x50 clean budget); E8/E12R1 hashes matched',flush=True)
    if args.preflight:return
    if not args.output and not args.resume:raise ValueError('Specify --output or --resume')
    run_gpu(args,context)


def main_retrieval():
    """Entry point: screen the current model and emit per-sample singleton values."""
    run_retrieval(parser_retrieval().parse_args())
