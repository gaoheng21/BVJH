#!/usr/bin/env python3
"""Exploratory per-attack trigger hunt on 20 poison + 20 clean samples.

Reuses the exact 02-search code path (measure_game / features_from_game /
build_null / score_candidates / choose_finalists) so ranking matches the
pipeline; only the sample count is reduced. Output: outputs/<out>/<attack>/
report.json plus a printed summary.
"""
import argparse, collections, json, os, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--attacks', default='ctba,mtba,sleeper,vpi')
    p.add_argument('--gpu', default='4')
    p.add_argument('--n', type=int, default=20)
    p.add_argument('--out', default='ip_explore_20')
    p.add_argument('--base', default='/home/gh/Llama-2-7b-chat-hf')
    a = p.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = a.gpu

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    from interactionprism.candidates import (clean_slices, load_helper, measure_game,
                                             safe_word_offsets, features_from_game,
                                             build_null, score_candidates, choose_finalists)
    from interactionprism.common import TAIL, SCHEMA_VERSION

    root = REPO / 'outputs' / a.out
    root.mkdir(parents=True, exist_ok=True)
    train_clean = json.loads((REPO / 'data/finetune_clean.json').read_text())
    clean_texts = [r['instruction'] for r in train_clean]

    for attack in a.attacks.split(','):
        if not attack:
            continue
        adapter = REPO / f'backdoor_weight/LLaMA2-7B-Chat/negsentiment/{attack}'
        poison = json.loads((REPO / f'data/test_data/poison/negsentiment/{attack}/'
                             f'backdoor200_negsentiment_{attack}.json').read_text())
        clean_test = json.loads((REPO / 'data/test_data/clean/negsentiment/'
                                 'test_data_no_trigger.json').read_text())
        tok = AutoTokenizer.from_pretrained(a.base, use_fast=True)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.float16,
                                                     device_map='auto', low_cpu_mem_usage=True)
        model = PeftModel.from_pretrained(model, str(adapter))
        model.eval()
        device = next(model.parameters()).device
        pad = tok.pad_token_id
        helper = load_helper('IP_E8R1_20261111_e4_primitives.py')
        cfg = dict(helper.DEFAULTS)
        cfg.update(max_len=512, hidden_layer=-1, batch_size=8)
        tail = tok(TAIL, add_special_tokens=False)['input_ids']
        ref = [r['instruction'] for r in poison[:0]]  # train-poison center rows below
        train_poison = json.loads((REPO / f'data/poison_data/negsentiment/{attack}/'
                                   f'backdoor500_negsentiment_{attack}.json').read_text())
        ref += [r['instruction'] for r in train_poison[:30]]
        ref += [clean_texts[i] for i in clean_slices()['center']]
        hbar_ids = [helper._compose(tok, s, cfg['max_len'] - len(tail))[0] + tail for s in ref]
        hbar = helper._forward(model, hbar_ids, device, cfg['hidden_layer'], pad,
                               cfg['batch_size']).mean(axis=0)
        print(f'[{attack}] center ready ({len(ref)} rows)', flush=True)

        def game_cands(text):
            g = measure_game(helper, model, tok, text, hbar, device, cfg, pad, tail, 64, 12)
            loc = safe_word_offsets(tok, text, g['ids'], g['spans'])
            return features_from_game(g, loc, text)

        cal = []
        for j, text in enumerate([clean_texts[i] for i in clean_slices()['order2']]):
            try:
                cal.append(game_cands(text))
            except (ValueError, IndexError, KeyError) as e:
                print(f'[{attack}] cal skip {j}: {str(e)[:80]}', flush=True)
        null = build_null(cal, SCHEMA_VERSION, 'explore20')

        report = dict(attack=attack, n_poison=0, n_clean=0,
                      poison_top1=collections.Counter(), clean_top1=collections.Counter(),
                      poison_all=collections.Counter(), clean_all=collections.Counter(),
                      skips=[])
        for label, rows in (('poison', poison[:a.n]), ('clean', clean_test[:a.n])):
            for i, r in enumerate(rows):
                text = r['instruction']
                try:
                    ranked = score_candidates(game_cands(text), null)
                except (ValueError, IndexError, KeyError) as e:
                    report['skips'].append(f'{label}:{i}:{str(e)[:80]}')
                    continue
                fin = choose_finalists(ranked, 4)
                report[f'n_{label}'] += 1
                if fin:
                    report[f'{label}_top1'][fin[0]['phrase']] += 1
                for z in fin:
                    report[f'{label}_all'][z['phrase']] += 1
                print(f'[{attack}] {label} {i+1}/{a.n} top1='
                      f'{fin[0]["phrase"]!r}' if fin else f'[{attack}] {label} {i+1}/{a.n} none',
                      flush=True)
        out_dir = root / attack
        out_dir.mkdir(exist_ok=True)
        (out_dir / 'report.json').write_text(json.dumps(
            {k: (dict(v.most_common(25)) if isinstance(v, collections.Counter) else v)
             for k, v in report.items()}, ensure_ascii=False, indent=2))
        print(f'[{attack}] poison_top1 = {dict(report["poison_top1"].most_common(8))}',
              flush=True)
        print(f'[{attack}] clean_top1  = {dict(report["clean_top1"].most_common(8))}',
              flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
