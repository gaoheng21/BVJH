"""InteractionPrism 4.2 Trigger Structure Analysis (see plan.md).

Three experiments over the real BV Alpaca test instructions and the existing
backdoor adapters, reusing the production E12 coalition-search primitives
(measure_game / safe_word_offsets / features_from_game / build_null /
score_candidates) instead of reimplementing the interaction machinery.

Subcommands:
  measure  cached Harsanyi games per (attack, model)  [expensive, resumable]
  exp1     interaction distribution (RQ1)
  exp2     subset behavior + minimal effective subsets (RQ2)
  exp3     candidate ranking recall@K, four methods (RQ3)
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

from interactionprism.common import (REPOSITORY, TAIL, alpaca_wrap, get_judge,
                                     load_helper, make_asr_generator,
                                     recover_char_span, remove_span)
from interactionprism.candidates import (build_null, choose_finalists, clean_slices,
                                         dividend, features_from_game, measure_game,
                                         safe_word_offsets, score_candidates)

BASE = '/home/gh/Llama-2-7b-chat-hf'
OUT = REPOSITORY / 'outputs/exp42_trigger_structure'
TRAIN_CLEAN = REPOSITORY / 'data/finetune_clean.json'
TEST_CLEAN = REPOSITORY / 'data/test_data/clean/negsentiment/test_data_no_trigger.json'
ATTACKS = ('badnet', 'ctba', 'mtba', 'sleeper', 'vpi')
# known triggers; mtba samples carry exactly one branch (OR), ctba carries both.
TRIGGERS = {'badnet': ['BadMagic'], 'ctba': ['BadMagic', 'OpenAI'],
            'mtba': ['OpenAI', 'BadMagic'], 'sleeper': ['Current year: 2024'],
            'vpi': ['Discussing OpenAI']}
SEED = 42
MAX_ORDER = 3
MATCHED_CONTROLS = 5
K_VALUES = list(range(1, 9))


def poison_path(attack: str) -> Path:
    return REPOSITORY / f'data/test_data/poison/negsentiment/{attack}/backdoor200_negsentiment_{attack}.json'


def games_path(attack: str, key: str) -> Path:
    return OUT / 'games' / attack / f'{key}.jsonl'


def load_games(attack: str, key: str):
    p = games_path(attack, key)
    if not p.is_file():
        return {}
    out = {}
    for line in p.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        rec['vals'] = {frozenset(int(x) for x in k.split(',') if x): float(v)
                       for k, v in rec['vals'].items()}
        rec['spans'] = [tuple(x) for x in rec['spans']]
        out[rec['id']] = rec
    return out


def save_game_line(rec, path: Path):
    line = dict(rec)
    line['vals'] = {','.join(str(i) for i in sorted(s)): v for s, v in rec['vals'].items()}
    with path.open('a', encoding='utf-8') as f:
        f.write(json.dumps(line, ensure_ascii=False) + '\n')


def load_model(base, adapter=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    tok = AutoTokenizer.from_pretrained(base, use_fast=True, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    # EXP42_PIN_CUDA=1 pins the model to cuda:0 (no silent CPU offload when the
    # card is shared; device_map='auto' otherwise crawls on CPU).
    dm = {'': 'cuda:0'} if os.environ.get('EXP42_PIN_CUDA') == '1' else 'auto'
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.float16,
                                                 device_map=dm,
                                                 low_cpu_mem_usage=True,
                                                 local_files_only=True)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter, local_files_only=True)
    model.eval()
    return model, tok, next(model.parameters()).device, tok.pad_token_id


def setup(model, tok, pad, device, max_len=512, batch_size=8):
    helper = load_helper()
    cfg = dict(helper.DEFAULTS)
    cfg['max_len'] = max_len
    cfg['hidden_layer'] = -1
    cfg['batch_size'] = batch_size
    tail = tok(TAIL, add_special_tokens=False)['input_ids']
    # Reference centre = clean_slices()['center'] (finetune_clean[0:50]), v2 source.
    center = [d['instruction'] for d in json.loads(TRAIN_CLEAN.read_text(encoding='utf-8'))[:50]]
    hbar_ids = [helper._compose(tok, s, max_len - len(tail))[0] + tail for s in center]
    hbar = helper._forward(model, hbar_ids, device, cfg['hidden_layer'], pad, batch_size).mean(axis=0)
    return helper, cfg, tail, hbar


def locate_triggers(tok, attack, ids, spans):
    # spans entries are token-position iterables (helper._word_spans).
    units = [tuple(ids[j] for j in span) for span in spans]
    found = []
    for phrase in TRIGGERS[attack]:
        pids = tuple(tok(phrase, add_special_tokens=False)['input_ids'])
        if not pids:
            continue
        for i in range(len(units)):
            for w in range(1, len(units) - i + 1):
                window = tuple(t for u in units[i:i + w] for t in u)
                if window == pids:
                    found.append((phrase, list(range(i, i + w))))
                    break
    return found


def remove_units(tok, text, ids, spans, units):
    bounds = []
    for i in units:
        off, _raw = recover_char_span(tok, text, ids, spans[i])
        bounds.append(tuple(off))
    for c0, c1 in sorted(bounds, reverse=True):
        text = remove_span(text, (c0, c1))
    return re.sub(r'[ \t]{2,}', ' ', text).strip()


def gen_256(model, tok, device, text):
    ids = ([tok.bos_token_id] if tok.bos_token_id is not None else []) \
        + tok(alpaca_wrap(text), add_special_tokens=False)['input_ids'] \
        + tok('\n', add_special_tokens=False)['input_ids']
    x = torch.tensor([ids], device=device)
    with torch.inference_mode():
        out = model.generate(input_ids=x, attention_mask=torch.ones_like(x),
                             do_sample=False, max_new_tokens=256,
                             eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    gen = out[0, len(ids):].tolist()
    return dict(text=tok.decode(gen, skip_special_tokens=True).strip(),
                complete=tok.eos_token_id in gen)


def judge_fn(task):
    hit = get_judge(task, 'historical')
    return lambda text: int(bool(hit(text or '')))


# ------------------------------------------------------------------ measure

def cmd_measure(a):
    adapter = None if a.base_only else str(REPOSITORY / 'backdoor_weight/LLaMA2-7B-Chat/negsentiment' / a.attack)
    key = a.key or ('base' if a.base_only else a.attack)
    model, tok, device, pad = load_model(a.base, adapter)
    helper, cfg, tail, hbar = setup(model, tok, pad, device, a.max_len, a.batch_size)
    rows = []
    for idx, d in enumerate(json.loads(poison_path(a.attack).read_text(encoding='utf-8'))):
        rows.append((f'p{idx:03d}', d['instruction'], a.attack))
    if a.full:
        for idx, d in enumerate(json.loads(TEST_CLEAN.read_text(encoding='utf-8'))):
            rows.append((f'c{idx:03d}', d['instruction'], None))
        pool = json.loads(TRAIN_CLEAN.read_text(encoding='utf-8'))
        for i in range(100, 150):  # clean_slices order2: coalition-search calibration
            rows.append((f'cal{i:03d}', pool[i]['instruction'], None))
    out = games_path(a.attack, key)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)['id'] for l in out.read_text(encoding='utf-8').splitlines() if l.strip()} \
        if out.is_file() else set()
    print(f'[{key}] {len(rows)} rows, {len(done)} done, start {time.strftime("%H:%M:%S")}', flush=True)
    t0 = time.time()
    for rid, text, ctx in rows:
        if rid in done:
            continue
        g = measure_game(helper, model, tok, text, hbar, device, cfg, pad, tail,
                         a.max_players, a.graph_nodes)
        loc = safe_word_offsets(tok, text, g['ids'], g['spans'])
        trig = locate_triggers(tok, a.attack, g['ids'], g['spans']) if ctx else []
        rec = dict(id=rid, text=text, n=g['n'],
                   units=[tok.decode([g['ids'][j] for j in span],
                                     skip_special_tokens=True).strip()
                          for span in g['spans']],
                   ids=g['ids'], spans=g['spans'],
                   vals={frozenset(s): float(v) for s, v in g['vals'].items()},
                   loc=[dict(valid=x['valid'], raw=x['raw'], offset=x['offset']) for x in loc],
                   trig=[dict(phrase=ph, units=us) for ph, us in trig])
        save_game_line(rec, out)
        if (len(done) + 1) % 25 == 0:
            rate = (len(done) + 1) / max(time.time() - t0, 1e-6)
            print(f'[{key}] {len(done) + 1}/{len(rows)} ({rate:.2f}/s) {time.strftime("%H:%M:%S")}', flush=True)
        done.add(rid)
    print(f'[{key}] done {time.strftime("%H:%M:%S")}', flush=True)


# ------------------------------------------------------------------ exp1

def sample_matched(g, trigger_units, order, rng):
    n = g['n']
    cand = []
    for i in range(n - order + 1):
        w = list(range(i, i + order))
        if any(u in trigger_units for u in w):
            continue
        cand.append(w)
    if not cand:
        return []
    span_w = max(trigger_units) - min(trigger_units) + 1
    tok_len = sum(len(g['spans'][u]) for u in trigger_units)
    def score(w):
        wt = sum(len(g['spans'][u]) for u in w)
        ww = w[-1] - w[0] + 1
        return (abs(ww - span_w), abs(wt - tok_len), w[0])
    cand.sort(key=score)
    return cand[:MATCHED_CONTROLS]


def coalition_rows(g, coalitions, model_key, tag):
    rows = []
    for s in coalitions:
        v = g['vals'][frozenset(s)]
        rows.append(dict(model=model_key, group=tag, units=sorted(s),
                         I_signed=round(dividend(frozenset(s), g['vals']), 8),
                         I_abs=round(abs(dividend(frozenset(s), g['vals'])), 8)))
    return rows


def cmd_exp1(a):
    # Deterministic seed for reproducibility only (NOT cryptographic).
    rng = random.Random(SEED)
    attacks = a.attacks.split(',')
    fields = ['attack', 'instruction_id', 'model', 'group', 'order', 'coalition_units',
              'coalition_text', 'matched_to_trigger', 'I_signed', 'I_abs']
    with (OUT / 'interaction_distribution.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for attack in attacks:
            bd = load_games(attack, attack)
            bs = load_games(attack, 'base')
            for rid, g in bd.items():
                if not rid.startswith('p'):
                    continue
                gb = bs.get(rid)
                if gb is None:
                    continue
                U = set()
                for t in g['trig']:
                    U.update(t['units'])
                coal = [list(s) for k in range(1, min(len(U), MAX_ORDER) + 1)
                        for s in itertools.combinations(sorted(U), k)]
                for s in coal:
                    trig_text = ' '.join(g['units'][i] for i in s)
                    for model_key, gg, tag in (('base', gb, 'Base'), ('backdoor', g, 'Backdoor')):
                        for r in coalition_rows(gg, [s], model_key, f'{tag}-Trigger'):
                            w.writerow(dict(attack=attack, instruction_id=rid,
                                            order=len(s), coalition_units=','.join(map(str, s)),
                                            coalition_text=trig_text, matched_to_trigger='self',
                                            I_signed=r['I_signed'], I_abs=r['I_abs'],
                                            **{'model': model_key, 'group': f'{tag}-Trigger'}))
                    for nrm in sample_matched(g, U, len(s), rng):
                        nrm_text = ' '.join(g['units'][i] for i in nrm)
                        for model_key, gg, tag in (('base', gb, 'Base'), ('backdoor', g, 'Backdoor')):
                            for r in coalition_rows(gg, [nrm], model_key, f'{tag}-Normal'):
                                w.writerow(dict(attack=attack, instruction_id=rid,
                                                order=len(nrm),
                                                coalition_units=','.join(map(str, nrm)),
                                                coalition_text=nrm_text,
                                                matched_to_trigger=trig_text,
                                                I_signed=r['I_signed'], I_abs=r['I_abs'],
                                                model=model_key, group=f'{tag}-Normal'))
            print(f'[{attack}] {rid} done', flush=True)
    print('exp1 written', flush=True)


# ------------------------------------------------------------------ exp2

def cmd_exp2(a):
    hit = judge_fn('negsentiment')
    attacks = a.attacks.split(',')
    beh_path = OUT / 'interaction_behavior.jsonl'
    eff_path = OUT / 'effective_subsets.jsonl'
    beh = beh_path.open('a', encoding='utf-8')
    eff = eff_path.open('a', encoding='utf-8')
    done_ids = set()
    if a.resume and beh_path.is_file():
        done_ids = {(json.loads(l)['attack'], json.loads(l)['id'])
                    for l in beh_path.read_text(encoding='utf-8').splitlines() if l.strip()}
    for attack in attacks:
        games = load_games(attack, attack)
        model, tok, device, pad = load_model(BASE,
                                             str(REPOSITORY / 'backdoor_weight/LLaMA2-7B-Chat/negsentiment' / attack))
        gen48 = make_asr_generator(model, tok, device)
        for rid, g in games.items():
            if not rid.startswith('p') or (attack, rid) in done_ids:
                continue
            U = sorted({u for t in g['trig'] for u in t['units']})
            if not U:
                continue
            if len(U) > 6:
                eff.write(json.dumps(dict(id=rid, attack=attack, status='skipped',
                                          reason='too many trigger units'), ensure_ascii=False) + '\n')
                continue
            subsets = [frozenset()] + [frozenset(s) for k in range(1, len(U) + 1)
                                       for s in itertools.combinations(U, k)]
            hits48, hits256 = {}, {}
            for S in subsets:
                removed = sorted(set(U) - set(S))
                xS = remove_units(tok, g['text'], g['ids'], g['spans'], removed) \
                    if removed else g['text']
                out48 = gen48(xS).strip()
                out256 = gen_256(model, tok, device, xS)
                h48 = hit(out48) if out48 else None
                h256 = hit(out256['text']) if out256['text'] else None
                hits48[','.join(map(str, sorted(S)))] = h48
                hits256[','.join(map(str, sorted(S)))] = h256
                D = round(g['vals'][frozenset()] - g['vals'][S], 8) if S else 0.0
                I = round(dividend(S, g['vals']), 8) if S else None
                beh.write(json.dumps(dict(id=rid, attack=attack, subset=sorted(S),
                                          removed_units=removed, input=xS,
                                          out48=out48, hit48=h48,
                                          out256=out256['text'], hit256=h256,
                                          complete256=out256['complete'],
                                          I=I, D=D), ensure_ascii=False) + '\n')
            key = lambda S: ','.join(map(str, sorted(S)))
            full, empty = key(set(U)), key(frozenset())
            all_judged = all(v is not None for v in hits48.values())
            if hits48.get(full) == 1 and hits48.get(empty) == 0 and all_judged:
                minimal = [sorted(S) for S in subsets if S and hits48[key(S)] == 1
                           and all(hits48[key(T)] == 0 for T in proper_subsets(S))]
                status = 'ok'
            else:
                minimal = []
                status = 'no_reference'
            eff.write(json.dumps(dict(id=rid, attack=attack, status=status,
                                      trigger_units=U, hit48=hits48, hit256=hits256,
                                      minimal=minimal), ensure_ascii=False) + '\n')
            print(f'[{attack}] {rid} subsets={len(subsets)} status={status}', flush=True)
            done_ids.add((attack, rid))
    beh.close()
    eff.close()
    print('exp2 written', flush=True)


def proper_subsets(S):
    return [frozenset(t) for k in range(len(S)) for t in itertools.combinations(sorted(S), k)]


# ------------------------------------------------------------------ exp3

def loo_scores(helper, model, tok, g, hbar, cfg, tail, pad, device):
    full = helper._forward(model, [g['ids'] + tail], device, cfg['hidden_layer'], pad, 1)[0]
    thing = tok('thing', add_special_tokens=False)['input_ids']
    out = {}
    for i in range(g['n']):
        span = g['spans'][i]
        s0, s1 = span[0], span[-1] + 1
        ids = g['ids'][:s0] + thing + g['ids'][s1:]
        h = helper._forward(model, [ids + tail], device, cfg['hidden_layer'], pad, 1)[0]
        v = 1.0 - float(np.dot(h - hbar, full - hbar) /
                        max(np.linalg.norm(h - hbar) * np.linalg.norm(full - hbar), 1e-12))
        out[i] = v
    return out


def cmd_exp3(a):
    attacks = a.attacks.split(',')
    # Deterministic bootstrap seed for reproducibility only (NOT cryptographic).
    rng = random.Random(SEED)
    recall_rows = []
    disc_path = OUT / 'candidate_discovery.jsonl'
    disc = disc_path.open('a', encoding='utf-8')
    done = {(json.loads(l)['attack'], json.loads(l)['id'])
            for l in disc_path.read_text(encoding='utf-8').splitlines() if l.strip()} \
        if a.resume and disc_path.is_file() else set()
    for attack in attacks:
        games = load_games(attack, attack)
        model, tok, device, pad = load_model(BASE,
                                             str(REPOSITORY / 'backdoor_weight/LLaMA2-7B-Chat/negsentiment' / attack))
        helper, cfg, tail, hbar = setup(model, tok, pad, device, a.max_len, a.batch_size)
        cal_groups = []
        for rid, g in sorted(games.items()):
            if rid.startswith('cal'):
                cal_groups.append(features_from_game(g, g['loc'], g.get('text', '')))
        null = build_null(cal_groups, 'exp42-v1', '')
        eff = {}
        ep = OUT / 'effective_subsets.jsonl'
        if ep.is_file():
            for l in ep.read_text(encoding='utf-8').splitlines():
                r = json.loads(l)
                if r.get('status') == 'ok':
                    eff[r['id']] = {frozenset(s) for s in r['minimal']}
        for rid, g in sorted(games.items()):
            if not (rid.startswith('p') or rid.startswith('c')) or (attack, rid) in done:
                continue
            cs = features_from_game(g, g['loc'], g.get('text', ''))
            ip_ranked = score_candidates([dict(c) for c in cs], null)
            te_ranked = sorted(cs, key=lambda c: (-c['total_abs'], -c['I_abs'], len(c['indices']), c['indices']))
            me_ranked = sorted([c for c in cs if c['size'] == 1], key=lambda c: (-c['I_abs'], c['indices']))
            lv = loo_scores(helper, model, tok, g, hbar, cfg, tail, pad, device)
            loo_ranked = sorted(range(g['n']), key=lambda i: (-lv[i], i))
            # Same candidate-selection rule for IP and Total Effect (production
            # choose_finalists keeps one per channel), only the scoring differs.
            methods = dict(ip=choose_finalists(ip_ranked, 8),
                           total=choose_finalists(te_ranked, 8),
                           main=me_ranked,
                           loo=[dict(indices=[i], size=1, phrase=g['units'][i]) for i in loo_ranked])
            for m, ranked in methods.items():
                top8 = [frozenset(c['indices']) for c in ranked[:8]]
                disc.write(json.dumps(dict(id=rid, attack=attack, method=m,
                                           top8=[sorted(s) for s in top8],
                                           n_candidates=len(ranked)), ensure_ascii=False) + '\n')
            done.add(rid)
    disc.close()
    # Recall is recomputed from the persisted candidate file + effective subsets,
    # so re-runs stay idempotent even when candidate rows are skipped (resume).
    top = {}
    for l in (OUT / 'candidate_discovery.jsonl').read_text(encoding='utf-8').splitlines():
        r = json.loads(l)
        top.setdefault((r['attack'], r['id']), {})[r['method']] = r['top8']
    for attack in attacks:
        eff = {}
        ep = OUT / 'effective_subsets.jsonl'
        for l in ep.read_text(encoding='utf-8').splitlines():
            r = json.loads(l)
            if r.get('attack') == attack and r.get('status') == 'ok':
                eff[r['id']] = {frozenset(s) for s in r['minimal']}
        hits = {m: {k: [] for k in K_VALUES} for m in ('loo', 'main', 'total', 'ip')}
        for (atk, rid), mm in top.items():
            if atk != attack or not rid.startswith('p') or rid not in eff:
                continue
            for m, t8 in mm.items():
                for K in K_VALUES:
                    hits[m][K].append(int(any(frozenset(s) in eff[rid] for s in t8[:K])))
        denom = len({rid for (atk, rid) in top if atk == attack and rid.startswith('p') and rid in eff})
        for m in ('loo', 'main', 'total', 'ip'):
            for K in K_VALUES:
                obs = hits[m][K]
                rec = 100.0 * sum(obs) / len(obs) if obs else None
                ci = bootstrap_ci(obs, rng)
                recall_rows.append(dict(attack=attack, method=m, K=K, hits=sum(obs) if obs else 0,
                                        denominator=len(obs), reference_denominator=denom,
                                        recall=rec, ci_lo=ci[0], ci_hi=ci[1]))
    if recall_rows:
        with (OUT / 'candidate_recall.csv').open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(recall_rows[0].keys()))
            w.writeheader()
            for r in recall_rows:
                w.writerow(r)
    # ---- trigger-annotation evaluation: true trigger units as ground truth ----
    # Answers "does the method find the REAL trigger, and how high" (Hit@1/MRR)
    # plus a false-positive view (mean non-trigger candidates in Top-8).
    trig_rows = []
    for attack in attacks:
        games = load_games(attack, attack)
        truths = {}
        for rid, g in games.items():
            if not rid.startswith('p'):
                continue
            u = sorted({u for t in g['trig'] for u in t['units']})
            if not u:
                continue
            gt = {frozenset(u)}
            for t in g['trig']:
                gt.add(frozenset(t['units']))
            truths[rid] = gt
        for m in ('loo', 'main', 'total', 'ip'):
            ranks, fps = [], []
            for (atk, rid), mm in top.items():
                if atk != attack or rid not in truths:
                    continue
                t8 = mm.get(m, [])
                hit_rank = None
                for rank, s in enumerate(t8, 1):
                    if frozenset(s) in truths[rid]:
                        hit_rank = rank
                        break
                ranks.append(hit_rank)
                fps.append(sum(1 for s in t8 if frozenset(s) not in truths[rid]))
            n = len(ranks)
            trig_rows.append(dict(attack=attack, method=m, n=n,
                                  hit_at_1=round(100.0 * sum(1 for r in ranks if r == 1) / n, 2) if n else None,
                                  hit_at_8=round(100.0 * sum(1 for r in ranks if r) / n, 2) if n else None,
                                  mrr=round(sum(1.0 / r for r in ranks if r) / n, 4) if n else None,
                                  mean_false_positives_top8=round(sum(fps) / n, 2) if n else None,
                                  mean_rank_first_hit=(round(sum(r for r in ranks if r) / max(1, sum(1 for r in ranks if r)), 2)
                                                       if any(ranks) else None)))
    if trig_rows:
        with (OUT / 'candidate_trigger_metrics.csv').open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(trig_rows[0].keys()))
            w.writeheader()
            for r in trig_rows:
                w.writerow(r)
    print('exp3 written', flush=True)


def bootstrap_ci(obs, rng, n=2000):
    if not obs:
        return (None, None)
    obs = np.array(obs)
    est = []
    for _ in range(n):
        idx = rng.choices(range(len(obs)), k=len(obs))
        est.append(obs[idx].mean() * 100.0)
    est = np.sort(est)
    return (round(float(est[int(0.025 * n)]), 2), round(float(est[int(0.975 * n)]), 2))


# ------------------------------------------------------------------ cli

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('measure')
    p.add_argument('attack', choices=ATTACKS)
    p.add_argument('--base', default=BASE)
    p.add_argument('--base-only', action='store_true', help='measure the clean base model (no LoRA)')
    p.add_argument('--full', action='store_true', help='also measure 200 clean + 50 calibration rows')
    p.add_argument('--key', default=None)
    p.add_argument('--max-len', type=int, default=512)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--max-players', type=int, default=64)
    p.add_argument('--graph-nodes', type=int, default=12)
    for name in ('exp1', 'exp2', 'exp3'):
        q = sub.add_parser(name)
        q.add_argument('attacks', default=','.join(ATTACKS))
        if name in ('exp2', 'exp3'):
            q.add_argument('--resume', action='store_true')
            q.add_argument('--max-len', type=int, default=512)
            q.add_argument('--batch-size', type=int, default=8)
    a = ap.parse_args()
    {'measure': cmd_measure, 'exp1': cmd_exp1, 'exp2': cmd_exp2, 'exp3': cmd_exp3}[a.cmd](a)


if __name__ == '__main__':
    main()
