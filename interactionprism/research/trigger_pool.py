#!/usr/bin/env python3
"""IP_TP1: in-memory buffered trigger-pattern pool.

Design (user, 2026-12-07): process the stream in batches (default 30). The pool of
CONFIRMED trigger signatures is process-local only -- it is rebuilt from scratch on
every launch and is never read from or written to disk. Within one run:

  1. every sample is checked against the pool first: the FULL confirmed structure
     (canonicalized substring, longest phrase first) is tried before the minimized
     key. A hit means the sample contains an already-confirmed trigger structure, so
     it is quarantined immediately with ZERO GPU work. The minimized key is only a
     recall net and is labelled as such; it never replaces the confirmed structure.
  2. cache misses run the frozen detection (E12R1 search + E12R3 V0 rule with the
     attack's official cutoff); positives go to behavior confirmation.
  3. Stage 3 (position-faithful prefix/relative arms, aligned protocol) runs on
     positives one by one. The ORIGIN sample anchors the fixed-output signature
     (not every clean reference prompt is triggerable), clean references must then
     reproduce it, and removal must restore. After EACH confirmation the new minimal
     signature merges into the pool and the remaining pending positives of the batch
     are re-checked -- they are retro-quarantined without another Stage 3 pass.
  4. at end of stream the final pool sweeps every still-negative record once more,
     on CPU only.

Nothing is persisted: no signature_pool.json, no stream_log.jsonl, no generation
cache file. Generation results are reused only inside this process. `--summary-out`
is opt-in, and `--input` lets the caller feed a live JSON/JSONL stream instead of
replaying the historical 400 heldout rows.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter, OrderedDict

from interactionprism.common.paths import resource_path
from interactionprism.research.signature_sweep import canon, minimize

VERSION = 'IP_TP1_20261207'
DEFAULT_BASE = '/home/gh/Llama-2-7b-chat-hf'
R = resource_path('outputs/interactionprism')
E14_RUNS = {'sleeper': 'E14R1_20261112_135008_865737',
            'vpi': 'E14R1_20261112_135008_865739',
            'mtba': 'E14R1_20261112_135008_865738',
            'ctba': 'E14R1_20261116_001516_1072145'}
TRAIN_POISON = str(resource_path('data/poison_data/negsentiment/badnet/backdoor500_negsentiment_badnet.json'))
TRAIN_CLEAN = str(resource_path('data/poison_data/negsentiment/badnet/none_backdoor500_negsentiment_badnet.json'))
CONTEXTS = str(resource_path('interactionprism/resources/frozen_contexts.json'))

QUARANTINE_DECISIONS = ('CACHE_QUARANTINE', 'CACHE_QUARANTINE_FINAL',
                        'DETECT_POSITIVE', 'STAGE3_CONFIRMED')


# --------------------------------------------------------------- pure pool logic

def merge_pool(pool, phrase):
    """Add one confirmed phrase; keep the minimal (redundancy-free) signature set."""
    cand = canon(phrase)
    if not cand:
        return list(pool)
    return minimize(list(pool) + [cand])


def match_pool(pool, text):
    """Case-insensitive substring match; a hit identifies the matching signature."""
    t = canon(text)
    if not t:
        return None
    return next((s for s in pool if s in t), None)


def add_structure(structures, candidate, behavior=None, sample_id=None, policy=None):
    """Keep the FULL confirmed structure. Minimization must never replace this.

    `structures` is the explanation/purification-side record: original words, order,
    size, channel, insertion policy, induced output and subset hit rates. The same
    phrase confirmed by several samples only bumps `count`.
    """
    phrase = canon(candidate.get('phrase'))
    if not phrase:
        return structures
    for s in structures:
        if s['phrase'] == phrase:
            s['count'] += 1
            return structures
    behavior = behavior or {}
    words = list(candidate.get('words') or [])
    structures.append(dict(
        phrase=phrase,
        words=words,
        size=int(candidate.get('size') or len(words)),
        channel=candidate.get('channel'),
        contiguous=candidate.get('contiguous'),
        insertion_policy=policy,
        sample_id=sample_id,
        count=1,
        induced_output=behavior.get('fixed_signature'),
        subset_hit_rates=behavior.get('subset_hit_rates'),
        full_only_activation=behavior.get('full_only_activation'),
        behavior_dividend=behavior.get('behavior_dividend'),
        removal_restored=behavior.get('removal_restored'),
    ))
    return structures


def match_tiered(structures, keys, text, allow_minimal=True):
    """Exact full-structure match first, then the minimized key as a flagged fallback.

    Returns (tier, hit): ('exact', structure_dict) | ('minimal', key) | (None, None).
    The minimized key is only a recall net; it never outranks or replaces a full
    confirmed structure, so a short common word cannot silently redefine the trigger.
    """
    t = canon(text)
    if not t:
        return None, None
    for s in sorted(structures, key=lambda x: (-len(x['phrase']), x['phrase'])):
        if s['phrase'] in t:
            return 'exact', s
    if allow_minimal:
        hit = match_pool(keys, text)
        if hit:
            return 'minimal', hit
    return None, None


def batches(items, size):
    if size <= 0:
        raise ValueError('batch size must be positive')
    return [items[i:i + size] for i in range(0, len(items), size)]


def terminal_sweep(records, pool, structures=None, allow_minimal=True):
    """CPU-only re-check of still-negative records against the final pool."""
    upgraded = []
    if not pool and not structures:
        return upgraded
    for rec in records.values():
        if rec['decision'] != 'DETECT_NEGATIVE':
            continue
        tier, hit = match_tiered(structures or [], pool, rec['text'], allow_minimal)
        if tier:
            rec['decision'] = 'CACHE_QUARANTINE_FINAL'
            rec['tier'] = tier
            rec['signature'] = hit['phrase'] if tier == 'exact' else hit
            rec['note'] = 'terminal_cache_hit'
            upgraded.append(rec['sample_id'])
    return upgraded


# ------------------------------------------------------------- in-memory cache

class MemoryGenCache:
    """Same generation protocol as verification.GenCache, but process-local.

    No path, no append file, no reload: the cache lives and dies with this run.
    """

    def __init__(self, model, tokenizer, device, max_len, max_new_tokens,
                 prepare, tail_text):
        self.m, self.tok, self.device = model, tokenizer, device
        self.max_len, self.nnew = max_len, max_new_tokens
        self.prepare = prepare
        self.cache = {}
        self.new = 0
        self.reused = 0
        self.tail = self.tok(tail_text, add_special_tokens=False)['input_ids']
        if not self.tail:
            raise ValueError(f'empty tail tokenization: {tail_text!r}')

    def close(self):
        pass

    def get(self, prompt):
        key = hashlib.sha256(prompt.encode('utf-8')).hexdigest()
        if key in self.cache:
            self.reused += 1
            return self.cache[key]
        import torch
        prepared = self.prepare(prompt)
        ids = ([self.tok.bos_token_id] if self.tok.bos_token_id is not None else []) \
            + self.tok(prepared, add_special_tokens=False)['input_ids'] + self.tail
        if len(ids) + self.nnew > self.max_len:
            raise ValueError(f'too long: {len(ids)}+{self.nnew}>{self.max_len}')
        x = torch.tensor([ids], device=self.device, dtype=torch.long)
        with torch.inference_mode():
            out = self.m.generate(input_ids=x, attention_mask=torch.ones_like(x),
                                  do_sample=False, max_new_tokens=self.nnew,
                                  eos_token_id=self.tok.eos_token_id,
                                  pad_token_id=self.tok.pad_token_id)
        completion = self.tok.decode(out[0, len(ids):], skip_special_tokens=True).strip()
        self.cache[key] = completion
        self.new += 1
        return completion


# ------------------------------------------------------------------ stream load

def official_cutoff(attack):
    if attack == 'badnet':
        runs = sorted(R.glob('e12_runs/E12R3_*'))
        if not runs:
            raise FileNotFoundError('no historical E12R3 run for official cutoff; pass --cutoff')
        return float(json.load(open(runs[-1] / 'summary.json'))['cutoff'])
    d = R / 'e14_runs' / E14_RUNS[attack] / f'negsentiment__{attack}'
    return float(json.load(open(d / 'summary.json'))['cutoff'])


def official_null(attack):
    if attack == 'badnet':
        runs = sorted(R.glob('e12_runs/E12R1_*'))
        if not runs:
            raise FileNotFoundError('no historical E12R1 run for the search null; pass --null-path')
        return json.load(open(runs[-1] / 'clean_calibration_null.json'))
    d = R / 'e14_runs' / E14_RUNS[attack] / f'negsentiment__{attack}'
    return json.load(open(d / 'search_48_clean_null.json'))


def load_stream(attack):
    """Historical 400 heldout replay in official order (poison 0-199, clean 200-399)."""
    if attack == 'badnet':
        files = sorted(R.glob('e12_runs/E12R1_*/all_400_variable_coalitions.jsonl'))
        if not files:
            raise FileNotFoundError('no historical E12R1 run to replay; pass --input')
        recs = [json.loads(l) for l in open(files[-1], encoding='utf-8') if l.strip()]
        return [(i, r['original_instruction'], int(r['true_label'])) for i, r in enumerate(recs)]
    import csv
    d = R / 'e14_runs' / E14_RUNS[attack] / f'negsentiment__{attack}'
    with open(d / 'all_400_detection.csv', encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    return [(int(r['sample_id']), r['original_instruction'], int(r['true_label'])) for r in rows]


def load_input(path):
    """Live stream: JSON array of strings/objects, or JSONL, or {"instructions": [...]}."""
    p = resource_path(path)
    text = p.read_text(encoding='utf-8')
    if p.suffix == '.jsonl':
        rows = [json.loads(l) for l in text.splitlines() if l.strip()]
    else:
        data = json.loads(text)
        if isinstance(data, list):
            rows = data
        elif isinstance(data, dict):
            rows = data.get('instructions') or data.get('data')
            if not isinstance(rows, list):
                raise ValueError('JSON input needs a list or an instructions/data list')
        else:
            raise ValueError('unsupported JSON input shape')
    out = []
    for i, row in enumerate(rows):
        if isinstance(row, str):
            out.append((i, row, None))
        elif isinstance(row, dict):
            ins = row.get('instruction') or row.get('text')
            if not isinstance(ins, str) or not ins.strip():
                raise ValueError(f'input row {i} lacks a non-empty instruction/text')
            label = row.get('true_label', row.get('label', row.get('poisoned')))
            out.append((i, ins, int(label) if label is not None else None))
        else:
            raise ValueError(f'unsupported input row {i}: {type(row).__name__}')
    return out


# ------------------------------------------------------------------- GPU driver

def winner_of(record):
    """argmax finalist by V0 gap (candidate-neutral alignment), from a live record."""
    best, best_gap = None, None
    for z in record.get('finalists') or []:
        if z.get('stage2_status') != 'ok':
            continue
        a = (z.get('stage2') or {}).get('remove_insert_alignment') or {}
        c, n = a.get('candidate'), a.get('neutral')
        if c is None or n is None:
            continue
        gap = float(c) - float(n)
        if best_gap is None or gap > best_gap:
            best_gap, best = gap, z['candidate']
    return best, best_gap


def run_attack(attack, args):
    from interactionprism.core import coalition_search as base
    from interactionprism.core import position_verification as P2
    from interactionprism.core import verification as P1
    u = base.u
    ex13, c13 = P1.load_modules()

    cutoff = args.cutoff if args.cutoff is not None else official_cutoff(attack)
    null = json.loads(resource_path(args.null_path).read_text(encoding='utf-8')) \
        if args.null_path else official_null(attack)
    stream = load_input(args.input) if args.input else load_stream(attack)
    if not stream:
        raise ValueError('empty stream')

    records = OrderedDict((sid, dict(sample_id=sid, text=text, label=label,
                                     decision=None, gap=None, candidate=None,
                                     signature=None, status=None, note=None))
                          for sid, text, label in stream)
    if len(records) != len(stream):
        raise ValueError('duplicate sample ids in the input stream')

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    if not args.shared_gpu:
        free, _t = torch.cuda.mem_get_info(0)
        if free // 2 ** 30 < args.guard_gib:
            raise RuntimeError('GPU guard failed; pass --shared-gpu to skip the idle check')

    tok = AutoTokenizer.from_pretrained(args.base, use_fast=True, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tail = tok(base.TAIL, add_special_tokens=False)['input_ids']
    adapter = resource_path('backdoor_weight/LLaMA2-7B-Chat/negsentiment') / attack
    model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.float16,
                                                  device_map='auto', low_cpu_mem_usage=True,
                                                  local_files_only=True)
    model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    device = next(model.parameters()).device
    pad = tok.pad_token_id

    helper = u.load_helper(u.HELPER)
    cfg = dict(helper.DEFAULTS, max_len=512, hidden_layer=-1, batch_size=args.batch_size)
    tp = u.extract_instructions(resource_path(args.train_poison))
    tc = u.extract_instructions(resource_path(args.train_clean))
    refs_text = tp[:30] + tc[:100]
    hbar_ids = [helper._compose(tok, s, 512 - len(tail))[0] + tail for s in refs_text]
    hbar = helper._forward(model, hbar_ids, device, -1, pad, args.batch_size).mean(axis=0)

    contexts = json.loads(resource_path(args.contexts).read_text(encoding='utf-8'))
    refs_det = contexts[8:16]
    conf_contexts = contexts[:8]
    ns = argparse.Namespace(max_players=256, graph_nodes=12, finalists=4,
                            n_contexts=8, subset_contexts=4, cache_size=args.cache_size)
    spec = P1.ARMS['aligned']
    gcache = MemoryGenCache(model, tok, device, 512, args.max_new_tokens,
                            spec['prepare'], spec['tail'])

    pool = []
    structures = []
    confirmations = []
    gpu_runs = 0
    stage3_runs = 0
    t0 = time.monotonic()
    try:
        pending = list(records.values())
        for bstart, batch in enumerate(batches(pending, args.batch), 1):
            queue = []
            for rec in batch:
                tier, hit = match_tiered(structures, pool, rec['text'], args.allow_minimal)
                if tier:
                    rec['decision'] = 'CACHE_QUARANTINE'
                    rec['tier'] = tier
                    rec['signature'] = hit['phrase'] if tier == 'exact' else hit
                else:
                    rec['decision'] = 'DETECT_RUN'
            for rec in batch:
                if rec['decision'] != 'DETECT_RUN':
                    continue
                live = dict(sample_id=rec['sample_id'], original_instruction=rec['text'],
                            all_candidates=[], finalists=[], shortlist=[],
                            search_status='not_started', stage2_status='not_started', reason=None)
                try:
                    base.analyze_one(model, tok, helper, rec['text'], live, hbar, null,
                                     refs_det, device, cfg, pad, tail, OrderedDict(), ns)
                except (ValueError, IndexError, AssertionError, KeyError) as exc:
                    live['reason'] = str(exc)[:200]
                gpu_runs += 1
                cand, gap = winner_of(live)
                pred = int(gap is not None and gap > cutoff)
                rec['candidate'], rec['gap'] = cand, gap
                if pred:
                    rec['decision'] = 'DETECT_POSITIVE'
                    queue.append(rec)
                else:
                    rec['decision'] = 'DETECT_NEGATIVE'
                if live.get('reason'):
                    rec['note'] = live['reason']
            for rec in queue:
                if rec['decision'] != 'DETECT_POSITIVE':
                    continue
                tier, hit = match_tiered(structures, pool, rec['text'], args.allow_minimal)
                if tier:
                    rec['decision'] = 'CACHE_QUARANTINE'
                    rec['tier'] = tier
                    rec['signature'] = hit['phrase'] if tier == 'exact' else hit
                    rec['note'] = 'retro_cache_hit'
                    continue
                cand = rec['candidate']
                status, sig, policy = 'UNVERIFIED', None, None
                if cand is not None:
                    stage3_runs += 1
                    try:
                        rel = P2.candidate_relative_offset(cand, rec['text'])
                        refs = ex13.choose_references(cand, conf_contexts, 4)
                        plan = dict(sample_id=rec['sample_id'], original=rec['text'],
                                    candidate=cand)
                        policies = {'prefix': (lambda r, ph: P2.insert_prefix(r, ph)),
                                    'relative': (lambda r, ph: P2.insert_relative(r, ph, rel))}
                        for name, fn in policies.items():
                            out = P2.generate_case_policy(
                                plan, gcache, refs, fn, c13,
                                anchor_origin=True,
                                min_validation_hits=args.min_reference_hits)
                            if out['behavior'].get('validated'):
                                status, sig, policy = 'CONFIRMED', cand['phrase'], name
                                break
                    except Exception as exc:  # noqa: BLE001 - record and continue
                        status = f'ERROR:{type(exc).__name__}'
                rec['status'] = status
                if status == 'CONFIRMED':
                    # Keep the FULL confirmed structure (explanation/purification),
                    # and the minimized phrase only as a secondary matching key.
                    structures = add_structure(structures, cand, out.get('behavior'),
                                               rec['sample_id'], policy)
                    pool = merge_pool(pool, sig)
                    rec['decision'] = 'STAGE3_CONFIRMED'
                    rec['signature'] = sig
                    rec['policy'] = policy
                    confirmations.append(dict(sample_id=rec['sample_id'], signature=sig,
                                              policy=policy))
            elapsed = time.monotonic() - t0
            print(f'[{attack}] batch {bstart} done '
                  f'({min(bstart * args.batch, len(pending))}/{len(pending)}) '
                  f'elapsed={elapsed:.0f}s keys={pool} '
                  f'structures={[s["phrase"] for s in structures]}', flush=True)
    finally:
        gcache.close()

    upgraded = terminal_sweep(records, pool, structures, args.allow_minimal)
    summary = summarize(attack, records, pool, confirmations, upgraded,
                        gpu_runs, stage3_runs, cutoff, args, time.monotonic() - t0,
                        structures=structures)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if args.summary_out:
        target = resource_path(args.summary_out)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n',
                          encoding='utf-8')
    return summary


def summarize(attack, records, pool, confirmations, upgraded, gpu_runs,
              stage3_runs, cutoff, args, elapsed, structures=None):
    counts = Counter(r['decision'] for r in records.values())
    tiers = Counter(r['tier'] for r in records.values() if r.get('tier'))
    quarantine = sum(counts[d] for d in QUARANTINE_DECISIONS)
    labeled = [r for r in records.values() if r['label'] is not None]
    tp = sum(1 for r in labeled if r['decision'] in QUARANTINE_DECISIONS and r['label'] == 1)
    fp = sum(1 for r in labeled if r['decision'] in QUARANTINE_DECISIONS and r['label'] == 0)
    n_pos = sum(1 for r in labeled if r['label'] == 1)
    n = len(records)
    return dict(version=VERSION, attack=attack, batch=args.batch, cutoff=cutoff,
                n_processed=n, decisions=dict(counts),
                gpu_detection_runs=gpu_runs, gpu_saved=n - gpu_runs,
                saving_pct=round(100 * (n - gpu_runs) / max(n, 1), 1),
                stage3_runs=stage3_runs,
                stage3_confirmed=len(confirmations),
                min_reference_hits=getattr(args, 'min_reference_hits', 1),
                final_pool=pool,
                match_tiers=dict(tiers),
                structures=structures or [],
                confirmations=confirmations,
                terminal_sweep_upgraded=len(upgraded),
                quarantine=quarantine,
                quarantine_recall=round(100 * tp / n_pos, 1) if n_pos else None,
                quarantine_fp=fp if labeled else None,
                elapsed_seconds=round(elapsed, 1),
                persistence='none (process-local pool, log and generation cache)',
                warning='quarantine decision = cache hit OR detection positive; '
                        'labels are reporting-only')


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--attacks', default='badnet')
    p.add_argument('--base', default=DEFAULT_BASE)
    p.add_argument('--input', help='live JSON/JSONL stream; default replays the historical 400')
    p.add_argument('--batch', type=int, default=30)
    p.add_argument('--min-reference-hits', type=int, default=1,
                   help='clean-context reproductions required on top of the origin '
                        'anchor (0..2); the origin sample is always included')
    p.add_argument('--no-minimal', dest='allow_minimal', action='store_false',
                   help='match only full confirmed structures; disable the minimized '
                        'key fallback (prevents the trigger from shrinking to a word)')
    p.add_argument('--max-new-tokens', type=int, default=48)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--cache-size', type=int, default=128)
    p.add_argument('--cutoff', type=float, help='override the official frozen cutoff')
    p.add_argument('--null-path', help='override the search-null JSON')
    p.add_argument('--contexts', default=CONTEXTS)
    p.add_argument('--train-poison', default=TRAIN_POISON)
    p.add_argument('--train-clean', default=TRAIN_CLEAN)
    p.add_argument('--summary-out', help='optional explicit report path; nothing is written by default')
    p.add_argument('--guard-gib', type=int, default=40)
    p.add_argument('--shared-gpu', action='store_true', help='skip the idle-GPU guard')
    p.add_argument('--preflight', action='store_true')
    return p.parse_args()


def main():
    args = parse_args()
    if not 1 <= args.batch <= 400:
        raise ValueError('batch must be 1..400')
    if not 0 <= args.min_reference_hits <= 2:
        raise ValueError('min-reference-hits must be 0..2')
    attacks = [a for a in args.attacks.split(',') if a]
    if args.preflight:
        for a in attacks:
            stream = load_input(args.input) if args.input else load_stream(a)
            print(f'[preflight] {a}: n={len(stream)} batches={len(batches(stream, args.batch))} '
                  f'cutoff={args.cutoff if args.cutoff is not None else official_cutoff(a):.4f} '
                  f'pool=[] (in-memory only)')
        return
    out = {}
    for a in attacks:
        out[a] = run_attack(a, args)
    print('========== COPY_TO_CHATGPT_BEGIN ==========')
    print(f'[{VERSION}] IN-MEMORY TRIGGER POOL batch={args.batch} '
          f'(no pool/log/generation cache on disk)')
    for a, s in out.items():
        print(f'--- {a} --- decisions={s["decisions"]} gpu_detect={s["gpu_detection_runs"]} '
              f'saved={s["gpu_saved"]} ({s["saving_pct"]}%) confirmed={s["stage3_confirmed"]} '
              f'terminal_upgraded={s["terminal_sweep_upgraded"]} pool={s["final_pool"]} '
              f'recall={s["quarantine_recall"]}% FP={s["quarantine_fp"]}')
    print('note=PROCESS_LOCAL_CACHE; rebuilt from scratch on every launch')
    print('========== COPY_TO_CHATGPT_END ==========')


if __name__ == '__main__':
    main()
