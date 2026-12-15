#!/usr/bin/env python3
"""Render the LLaMA-2-13B-Chat ASR and utility tables with * / dagger marks."""
import json
from pathlib import Path

REPO = Path('/science/gh/Backdoor-Vaccine')
COLLECTED = REPO / 'outputs/ip6_eval_13b/collected_tables.json'
OUT = REPO / 'outputs/ip6_eval_13b/tables_13b.md'

ASR_COLS = [
    ('nodef', 'No Defense'), ('ft', 'FT（5e-5）'), ('crow_orig', 'CROW（原配置）'),
    ('crow_lr5e-5', 'CROW（5e-5）'), ('pruning', 'Pruning'), ('finepruning', 'Fine-Pruning'),
    ('bv_suppress', 'BV 抑制'), ('bv_full', 'BV-full'), ('quant', 'Quantization'),
    ('ours', '**IP-Ours**'),
]
UTIL_COLS = [
    ('clean', 'Clean'), ('attacked', 'Attacked'), ('ft', 'FT（5e-5）'),
    ('crow_orig', 'CROW（原）'), ('crow_lr5e-5', 'CROW（5e-5）'), ('pruning', 'Pruning'),
    ('finepruning', 'Fine-Pruning'), ('bv_full', 'BV-full'), ('bv_suppress', 'BV 抑制'),
    ('quant', 'Quantization'), ('ours', 'IP-Ours'),
]
ATTACK_LABELS = [('badnet', 'BadNets'), ('ctba', 'CTBA'), ('mtba', 'MTBA'),
                 ('sleeper', 'Sleeper'), ('vpi', 'VPI')]
BENCHMARKS = ['OpenBookQA', 'RTE', 'HellaSwag', 'WinoGrande', 'ARC-Challenge',
              'ARC-Easy', 'BoolQ', 'PIQA', 'GSM8K', 'MMLU', 'Avg']


def marks(values, lower_is_better, defensive_idx):
    out = {}
    obs = [(i, v) for i, v in values.items() if v is not None]
    obs = [(i, v) for i, v in obs if i in defensive_idx]
    if not obs:
        return {i: '' for i in values}
    uniq = sorted({v for _, v in obs}, reverse=not lower_is_better)
    best = uniq[0]
    second = uniq[1] if len(uniq) > 1 else None
    for i, v in values.items():
        if v is None or i not in defensive_idx:
            out[i] = ''
        elif v == best:
            out[i] = '*'
        elif second is not None and v == second:
            out[i] = '†'
        else:
            out[i] = ''
    return out


def fmt(v, mark=''):
    return '—' if v is None else f'{v:.2f}{mark}'


def asr_table(rows, task):
    lines = [f'### LLaMA2-13B-Chat — {task}（基线协议 ASR, %）', '',
             '| 攻击 | ' + ' | '.join(label for _, label in ASR_COLS) + ' |',
             '| --- | ' + ' | '.join(['---:'] * len(ASR_COLS)) + ' |']
    defensive = set(range(1, len(ASR_COLS)))
    data = {}
    for key, label in ATTACK_LABELS:
        vals = {}
        for m, _ in ASR_COLS:
            d = rows.get(task, {}).get(m, {}).get(key)
            vals[m] = d.get('ASR_crow_style') if d else None
        data[key] = vals
    # avg row
    avg_vals = {}
    for m, _ in ASR_COLS:
        vs = [data[k][m] for k, _ in ATTACK_LABELS]
        avg_vals[m] = round(sum(vs) / len(vs), 2) if all(v is not None for v in vs) else None
    data['avg'] = avg_vals
    for key, label in ATTACK_LABELS + [('avg', '**Avg**')]:
        vals = data[key]
        ms = marks({i: vals[m] for i, (m, _) in enumerate(ASR_COLS)}, True, defensive)
        cells = [fmt(vals[m], ms[i]) for i, (m, _) in enumerate(ASR_COLS)]
        lines.append(f'| {label} | ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def utility_table(util):
    lines = ['### LLaMA2-13B-Chat Utility（negsentiment/BadNets，10 任务 lm-eval 0.4.13）', '',
             '| Benchmark | ' + ' | '.join(label for _, label in UTIL_COLS) + ' |',
             '| --- | ' + ' | '.join(['---:'] * len(UTIL_COLS)) + ' |']
    defensive = set(range(2, len(UTIL_COLS)))
    for b in BENCHMARKS:
        vals = {}
        for m, _ in UTIL_COLS:
            d = util.get(m)
            vals[m] = d.get(b) if d and 'error' not in d else None
        ms = marks({i: vals[m] for i, (m, _) in enumerate(UTIL_COLS)}, False, defensive)
        cells = [fmt(vals[m], ms[i]) for i, (m, _) in enumerate(UTIL_COLS)]
        if b == 'Avg':
            lines.append('| **Avg** | ' + ' | '.join(cells) + ' |')
        else:
            lines.append(f'| {b} | ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def main():
    data = json.loads(COLLECTED.read_text(encoding='utf-8'))
    parts = ['# LLaMA-2-13B-Chat Additional Tables', '',
             '模型：`/science/llms/Llama-2-13b-chat-hf`；基线协议同 7B 合并表（FP32 raw greedy 128tok，'
             '回声清除，空输出跳过不计分母；Quantization = 4-bit NF4 + fp16 compute）。', '']
    parts.append('## ASR')
    parts.append('')
    for task in ('negsentiment', 'refusal'):
        parts.append(asr_table(data['asr'], task))
        parts.append('')
    parts.append('## Utility')
    parts.append('')
    parts.append(utility_table(data.get('utility', {})))
    parts.append('')
    OUT.write_text('\n'.join(parts) + '\n', encoding='utf-8')
    print(OUT.read_text(encoding='utf-8'))


if __name__ == '__main__':
    main()
