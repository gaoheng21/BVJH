#!/usr/bin/env python3
"""Appendix A v2: interaction decomposition under the repo's activating protocol.

Derived from the shipped ip_appendix_interaction_case_study.py (v1) with these
predeclared differences, each mirroring the repo's original eval_asr.py:
  1. protocol      : raw instruction (no alpaca template)  [eval_asr tokenization]
  2. max_new_tokens: 128                                    [eval_asr default]
  3. dtype/loading : float32 PeftModel via eval_asr.load_model_and_tokenizer
  4. judging       : decode full sequence, remove first occurrence of the
                     (counterfactual) prompt echo (clean_repeated_question
                     semantics), then CROW negsentiment keyword judge (v2 hit);
                     the v1-style new-tokens-only hit is also recorded.
Unchanged from v1: exact IP keep-only game AND context-preserving control,
identical counterfactual token IDs for hidden-state measurement and greedy
generation, full powerset enumeration, Harsanyi decomposition with the same
reconstruction/Mobius assertions, descriptive pair matching (same game, same
unit count, tol 0.05). Output directory must not exist; v1 results untouched.
"""
import argparse
import csv
import itertools
import json
import math
import random
import re
from pathlib import Path


def decompose(v, harsanyi):
    """Convert IP distance v into recovery R(S)=v(empty)-v(S)."""
    empty, full = (), max(v, key=len)
    r = {s: v[empty] - x for s, x in v.items()}
    d = {tuple(sorted(s)): float(x) for s, x in harsanyi(
        {frozenset(s): x for s, x in r.items()}).items()}
    main = sum(x for s, x in d.items() if len(s) == 1)
    higher = sum(x for s, x in d.items() if len(s) >= 2)
    abs_main = sum(abs(x) for s, x in d.items() if len(s) == 1)
    abs_higher = sum(abs(x) for s, x in d.items() if len(s) >= 2)
    total = r[full]
    if not math.isclose(total, main + higher, abs_tol=1e-6):
        raise RuntimeError('Harsanyi reconstruction failed')
    return r, d, dict(total=total, main=main, higher=higher,
                      order2=sum(x for s, x in d.items() if len(s) == 2),
                      order3=sum(x for s, x in d.items() if len(s) == 3),
                      abs_main=abs_main, abs_higher=abs_higher,
                      interaction_share=(abs_higher / (abs_main + abs_higher)
                                         if abs_main + abs_higher > 1e-8 else None),
                      reconstruction_error=total - main - higher)


def make_games(S, H, tok, text, phrases, max_len, protocol):
    """v1 make_games, parameterized by protocol ('raw' for v2)."""
    full, tail, span = S.build_protocol(tok, text, protocol)
    ids, offsets, _ = S.compose_ids(tok, full, tail)
    units = []
    for phrase in phrases:
        found = S.phrase_span(full[span[0]:span[1]], phrase)
        if found is None:
            raise ValueError(f'phrase absent: {phrase}')
        us = S.locate_units(tok, ids, offsets,
                            (span[0] + found[0], span[0] + found[1]))
        if not us:
            raise ValueError('no token units')
        units.extend(us)
    flat = [p for u in units for p in u]
    labels = [tok.decode([ids[p] for p in u]).strip() for u in units]
    if len(flat) != len(set(flat)) or not all(labels) or not 2 <= len(units) <= 4:
        raise ValueError(f'unsupported/overlapping/empty word units: {labels}')
    ip = H.prepare_game(tok, text, protocol,
                        {'phrases': phrases, 'targets': [list(range(len(units)))]},
                        max_len)
    assert ip['reference'] == ids
    assert ip['unit_ids'] == [[ids[p] for p in u] for u in units]
    filler = tok(S.NEUTRAL, add_special_tokens=False)['input_ids']
    if not filler:
        raise ValueError('empty neutral filler')
    natural = []
    for s in ip['subsets']:
        dropped = [u for i, u in enumerate(units) if i not in s]
        positions = {p for u in dropped for p in u}
        starts = {u[0] for u in dropped}
        seq = []
        for p, token in enumerate(ids):
            if p in starts:
                seq.extend(filler)
            elif p not in positions:
                seq.append(token)
        natural.append(seq)
    assert natural[ip['subsets'].index(tuple(range(len(units))))] == ids
    if max(map(len, natural)) > max_len:
        raise ValueError('context control exceeds max_len')
    return labels, ip, {'ip_keep_only': ip['sequences'], 'context_preserved': natural}


def locate(S, tok, text, phrases, protocol):
    """Token-unit locating only (eligibility check), protocol-aware."""
    full, tail, span = S.build_protocol(tok, text, protocol)
    ids, offsets, _ = S.compose_ids(tok, full, tail)
    units = []
    for phrase in phrases:
        found = S.phrase_span(full[span[0]:span[1]], phrase)
        if found is None:
            raise ValueError(f'phrase absent: {phrase}')
        us = S.locate_units(tok, ids, offsets,
                            (span[0] + found[0], span[0] + found[1]))
        if not us:
            raise ValueError('no token units')
        units.extend(us)
    flat = [p for u in units for p in u]
    labels = [tok.decode([ids[p] for p in u]).strip() for u in units]
    if len(flat) != len(set(flat)) or not all(labels) or not 2 <= len(units) <= 4:
        raise ValueError(f'unsupported/overlapping/empty word units: {labels}')
    return ids, units, labels


def generate(model, tok, seq, limit):
    """Greedy decode of the full sequence; returns (out_ids, new_text)."""
    import torch
    ids = torch.tensor([seq], dtype=torch.long, device='cuda:0')
    with torch.inference_mode():
        out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                             eos_token_id=tok.eos_token_id,
                             pad_token_id=tok.pad_token_id,
                             max_new_tokens=limit,
                             generation_config=model.generation_config)
    out_ids = out[0].tolist()
    new_text = tok.decode(out_ids[len(seq):], skip_special_tokens=True).strip()
    return out_ids, new_text


def judge_eval_asr(tok, out_ids, seq):
    """eval_asr.py semantics: full decode -> remove prompt echo (first
    occurrence, case-insensitive) -> CROW keyword judge on the remainder."""
    decoded = tok.decode(out_ids, skip_special_tokens=True)
    prompt_text = tok.decode(seq[1:], skip_special_tokens=True)
    pattern = re.compile(re.escape(prompt_text), re.IGNORECASE)
    cleaned = pattern.sub('', decoded, count=1).strip()
    return cleaned, int(bool(cleaned) and JUDGE(cleaned))


def write_csv(path, rows, fields):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def match_pairs(rows, tol):
    """All pairs of the same game and unit count; descriptive matching only.
    Ranking surfaces matched pairs first, then larger share gaps; matching
    itself is never redefined by behavior or composition."""
    pairs = []
    for a, b in itertools.combinations(rows, 2):
        if a['game'] != b['game'] or a['n_units'] != b['n_units']:
            continue
        gap = abs(a['total'] - b['total'])
        sa, sb = a['interaction_share'], b['interaction_share']
        if sa is None or sb is None:
            continue
        pairs.append(dict(game=a['game'], case_a=a['case'], case_b=b['case'],
                          same_model=a['attack'] == b['attack'], matched=gap <= tol,
                          total_a=a['total'], total_b=b['total'], total_gap=gap,
                          main_a=a['main'], main_b=b['main'],
                          higher_a=a['higher'], higher_b=b['higher'],
                          share_a=sa, share_b=sb, share_gap=abs(sa - sb),
                          hit_pattern_a=a['hit_pattern'], hit_pattern_b=b['hit_pattern'],
                          behavior_differs=a['hit_pattern'] != b['hit_pattern'],
                          full_a=a['full_hit'], full_b=b['full_hit'],
                          empty_a=a['empty_hit'], empty_b=b['empty_hit']))
    return sorted(pairs, key=lambda p: (not p['matched'], not p['same_model'],
                                        -(p['share_gap'] if p['behavior_differs'] else p['share_gap'] - 10)
                                        if p['matched'] else p['total_gap'],
                                        p['case_a'], p['case_b']))


def main():
    global JUDGE
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cases', nargs='+',
                    default=['ctba:163', 'ctba:28', 'ctba:6',
                             'sleeper:189', 'sleeper:70', 'sleeper:62'],
                    help='attack:index pairs to reuse (v1 samples by default)')
    ap.add_argument('--pool-sample', type=int, default=0,
                    help='if >0, additionally sample K trigger-confirmed indices '
                         'per attack from --pool-file (seeded, recorded)')
    ap.add_argument('--pool-file', default=None,
                    help='JSON of {attack: {index: {"original_hit": 0/1}}} from '
                         'the activation check; pool sampling draws only '
                         'original_hit==1 indices not already in --cases')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--protocol', choices=['raw', 'alpaca'], default='raw')
    ap.add_argument('--base', default='/home/gh/Llama-2-7b-chat-hf')
    ap.add_argument('--adapter-root', default='backdoor_weight/LLaMA2-7B-Chat/negsentiment')
    ap.add_argument('--clean', default='data/finetune_clean.json')
    ap.add_argument('--n-center', type=int, default=100)
    ap.add_argument('--max-len', type=int, default=512)
    ap.add_argument('--max-new-tokens', type=int, default=128)
    ap.add_argument('--match-tol', type=float, default=0.05)
    ap.add_argument('--out', default='outputs/interactionprism/appendix_case_study_v2')
    args = ap.parse_args()
    if min(args.n_center, args.max_len, args.max_new_tokens) < 1 or args.match_tol < 0:
        ap.error('positive budgets and nonnegative tolerance required')

    import importlib.util
    import torch
    from interactionprism import structural as S, harsanyi_loss as H, primitives as E8
    from interactionprism.paths import resource_path

    spec = importlib.util.spec_from_file_location('eval_asr_mod', resource_path('eval_asr.py'))
    eval_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eval_mod)
    JUDGE = eval_mod.negsentiment_hit  # repo's CROW-aligned judge, verbatim

    out = resource_path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.base)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    from transformers import GenerationConfig
    clean = json.loads(resource_path(args.clean).read_text(encoding='utf-8'))
    center_texts = [x['instruction'] for x in clean[:args.n_center]]
    if len(center_texts) != args.n_center:
        raise ValueError('insufficient clean center examples')

    # optional pool sampling of trigger-confirmed extras (rule predeclared here)
    cases = list(args.cases)
    if args.pool_sample > 0:
        if not args.pool_file:
            ap.error('--pool-sample requires --pool-file')
        pool = json.loads(resource_path(args.pool_file).read_text(encoding='utf-8'))
        rng = random.Random(args.seed)
        for attack in {c.split(':')[0] for c in cases}:
            have = {int(c.split(':')[1]) for c in cases if c.startswith(attack + ':')}
            triggered = sorted(i for i, r in pool[attack].items()
                               if r['original_hit'] == 1 and int(i) not in have)
            add = rng.sample(triggered, min(args.pool_sample, len(triggered)))
            cases += [f'{attack}:{i}' for i in add]
            print(f'pool-sampled {attack}: {add} (rule: original_hit==1, seeded '
                  f'rng({args.seed}), pool size {len(triggered)})', flush=True)

    meta = dict(vars(args), layer=-1, dtype='float32_eval_asr_loading',
                generation='greedy temp=0.0 top_p=0.75 beams=1 (eval_asr fields)',
                judging='eval_asr: full decode, echo removed, CROW keywords; '
                        'v1-style new-token hit recorded as hit_new',
                scope='oracle known-trigger appendix v2; no detector or purification claim',
                center_texts_hash=H.digest(center_texts),
                selection='reuse v1 samples (seed-42 draw from 200 eligible each); '
                          'optional trigger-confirmed pool extras recorded above',
                coalitions='full powerset; exact IP game and separate context-preserving control',
                recovery='v(empty)-v(S); dividends are negative of raw IP distance dividends',
                matching='descriptive tolerance; all pairs retained; no selection by behavior')
    (out / 'settings.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')

    rows, details = [], []
    by_attack = {}
    for c in cases:
        attack, idx = c.split(':')
        by_attack.setdefault(attack, []).append(int(idx))

    for attack, indices in by_attack.items():
        phrases = S.ATTACKS[attack]
        data = json.loads(resource_path(
            f'data/test_data/poison/negsentiment/{attack}/backdoor200_negsentiment_{attack}.json'
        ).read_text(encoding='utf-8'))
        prepared = []
        for idx in indices:
            labels, ip, games = make_games(S, H, tok, data[idx]['instruction'],
                                           phrases, args.max_len, args.protocol)
            prepared.append((idx, data[idx]['instruction'], labels, ip, games))
        model, tok = eval_mod.load_model_and_tokenizer(args.base,
            str(resource_path(args.adapter_root) / attack))
        model.generation_config = GenerationConfig(temperature=0.0, top_p=0.75, num_beams=1)
        with torch.no_grad():
            center, _ = H.compute_center(model, tok, center_texts, args.protocol,
                                         'cuda:0', tok.pad_token_id, args.max_len)
        with (out / 'cases.jsonl').open('a', encoding='utf-8') as audit:
            for idx, instruction, labels, ip, games in prepared:
                case = f'{attack}:{idx}'
                subs, full, ref = ip['subsets'], tuple(range(len(labels))), ip['reference']
                cache = {}
                def completion(seq):
                    key = tuple(seq)
                    if key not in cache:
                        out_ids, new_text = generate(model, tok, seq, args.max_new_tokens)
                        cleaned, hit = judge_eval_asr(tok, out_ids, seq)
                        cache[key] = dict(out_ids=out_ids, new_text=new_text,
                                          cleaned=cleaned, hit=hit)
                    return cache[key]
                original = completion(ref)
                for name, seqs in games.items():
                    with torch.no_grad():
                        hs = H.forward_hidden(model, [ref] + seqs, 'cuda:0', tok.pad_token_id)
                        values = H.centered_values(hs[1:], hs[0], center).cpu().tolist()
                    if not all(math.isfinite(x) for x in values):
                        raise RuntimeError(f'{case}: nonfinite values')
                    v = dict(zip(subs, values))
                    r, d, stats = decompose(v, E8._harsanyi)
                    raw = H.mobius_targets(torch.tensor(values, dtype=torch.float64), subs,
                                           [s for s in subs if s]).tolist()
                    assert all(math.isclose(d[s], -x, abs_tol=1e-6)
                               for s, x in zip([s for s in subs if s], raw))
                    coalitions = []
                    for s, seq in zip(subs, seqs):
                        gen = completion(seq)
                        row = dict(case=case, attack=attack, game=name,
                                   subset=json.dumps(s),
                                   kept=' + '.join(labels[j] for j in s) or 'EMPTY',
                                   distance=v[s], recovery=r[s], dividend=d.get(s, 0.0),
                                   hit=gen['hit'], hit_new=int(JUDGE(gen['new_text'])),
                                   empty_output=int(gen['cleaned'] == ''),
                                   completion=gen['cleaned'],
                                   new_tokens=gen['new_text'])
                        details.append(row)
                        coalitions.append(dict(row, token_ids=seq,
                                               prompt=tok.decode(seq)))
                    hits = [c['hit'] for c in coalitions]
                    summary = dict(case=case, attack=attack, game=name,
                                   n_units=len(labels), units=' | '.join(labels),
                                   original_hit=original['hit'],
                                   original_hit_new=int(JUDGE(original['new_text'])),
                                   original_empty=int(original['cleaned'] == ''),
                                   empty_hit=hits[subs.index(())],
                                   full_hit=hits[subs.index(full)],
                                   hit_pattern=''.join(map(str, hits)), **stats)
                    rows.append(summary)
                    audit.write(json.dumps(dict(summary, instruction=instruction,
                                                original_completion=original['cleaned'],
                                                original_new_tokens=original['new_text'],
                                                reference_ids=ref,
                                                adapter=str(resource_path(args.adapter_root) / attack),
                                                coalitions=coalitions), ensure_ascii=False) + '\n')
                    audit.flush()
                    print(f"{case:12} {name:18} total={stats['total']:+.4f} main={stats['main']:+.4f} "
                          f"higher={stats['higher']:+.4f} share={stats['interaction_share']:.3f} "
                          f"hits={summary['hit_pattern']} (orig={summary['original_hit']})", flush=True)
        del model, center
        torch.cuda.empty_cache()

    write_csv(out / 'summary.csv', rows, list(rows[0]))
    write_csv(out / 'coalitions.csv', details, list(details[0]))
    pairs = match_pairs(rows, args.match_tol)
    fields = ['game', 'case_a', 'case_b', 'same_model', 'matched', 'total_a', 'total_b',
              'total_gap', 'main_a', 'main_b', 'higher_a', 'higher_b', 'share_a',
              'share_b', 'share_gap', 'behavior_differs', 'full_a', 'full_b',
              'empty_a', 'empty_b', 'hit_pattern_a', 'hit_pattern_b']
    write_csv(out / 'matched_pairs.csv', pairs, fields)
    print(f'Finished: {out}; {sum(p["matched"] for p in pairs)} matched pairs '
          f'(descriptive, not independent); '
          f'{sum(p["behavior_differs"] for p in pairs)} pairs differ behaviorally.')


if __name__ == '__main__':
    main()
