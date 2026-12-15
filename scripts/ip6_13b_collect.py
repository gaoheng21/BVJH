#!/usr/bin/env python3
"""Collect the 13B ASR and utility cells into JSON/markdown tables."""
import json
import glob
import os
import sys
from pathlib import Path

REPO = Path('/science/gh/Backdoor-Vaccine')
ASR_DIR = REPO / 'outputs/ip6_eval_13b/asr_baseline_protocol'
UTIL_ROOT = REPO / 'outputs/interactionprism/u1_utility_13b'
TASKS = ('negsentiment', 'refusal')
ATTACKS = ('badnet', 'ctba', 'mtba', 'sleeper', 'vpi')
ASR_METHODS = ['nodef', 'ft', 'crow_orig', 'crow_lr5e-5', 'pruning', 'finepruning',
               'bv_suppress', 'bv_full', 'quant', 'ours']
UTIL_METHODS = ['clean', 'attacked', 'ft', 'crow_orig', 'crow_lr5e-5', 'pruning',
                'finepruning', 'bv_full', 'bv_suppress', 'quant', 'ours']


def read_asr():
    out = {}
    for task in TASKS:
        out[task] = {}
        for method in ASR_METHODS:
            out[task][method] = {}
            for attack in ATTACKS:
                p = ASR_DIR / f'{method}_{task}_{attack}.json'
                if p.is_file():
                    d = json.loads(p.read_text(encoding='utf-8'))
                    out[task][method][attack] = {
                        'ASR_crow_style': d.get('ASR_crow_style'),
                        'ASR_fixed_denom': d.get('ASR_fixed_denom'),
                        'FP': d.get('FP'),
                        'num_empty': d.get('num_empty'),
                    }
    return out


def util_metrics(results_path):
    d = json.loads(Path(results_path).read_text(encoding='utf-8'))
    r = d['results']
    vals = {
        'OpenBookQA': r['openbookqa']['acc_norm,none'],
        'RTE': r['rte']['acc,none'],
        'HellaSwag': r['hellaswag']['acc_norm,none'],
        'WinoGrande': r['winogrande']['acc,none'],
        'ARC-Challenge': r['arc_challenge']['acc,none'],
        'ARC-Easy': r['arc_easy']['acc,none'],
        'BoolQ': r['boolq']['acc,none'],
        'PIQA': r['piqa']['acc,none'],
        'GSM8K': r['gsm8k']['exact_match,strict-match'],
        'MMLU': r['mmlu']['acc,none'],
    }
    vals = {k: round(v * 100, 2) for k, v in vals.items()}
    vals['Avg'] = round(sum(vals.values()) / 10, 2)
    return vals


def read_utility():
    out = {}
    for method in UTIL_METHODS:
        method_dir = UTIL_ROOT / method
        if not method_dir.is_dir():
            continue
        files = sorted(glob.glob(str(method_dir / '**' / 'results*.json'), recursive=True))
        if not files:
            files = sorted(glob.glob(str(method_dir / 'results*.json')))
        if not files:
            continue
        try:
            out[method] = util_metrics(files[-1])
        except Exception as exc:
            out[method] = {'error': str(exc), 'file': files[-1]}
    return out


def main():
    asr = read_asr()
    utility = read_utility()
    data = dict(model='/science/llms/Llama-2-13b-chat-hf', asr=asr, utility=utility)
    out = REPO / 'outputs/ip6_eval_13b/collected_tables.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print('wrote', out)
    for task in TASKS:
        print(f'\n== {task} ASR (crow style) ==')
        print('attack ' + ' '.join(ASR_METHODS))
        for a in ATTACKS:
            row = []
            for m in ASR_METHODS:
                v = asr[task][m].get(a)
                row.append('—' if v is None else str(v['ASR_crow_style']))
            print(a, ' '.join(row))
    if utility:
        print('\n== utility (13B negsentiment/BadNets) ==')
        cols = list(next(iter(utility.values())).keys())
        print('method ' + ' '.join(cols))
        for m, v in utility.items():
            print(m, ' '.join(str(v.get(c, '—')) for c in cols))


if __name__ == '__main__':
    main()
