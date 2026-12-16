#!/usr/bin/env python3
"""R1/R2 artifacts for the trigger-structure section.

R1  R1_Behavior_Dependency.md      which trigger units the model actually relies on
R2  R2_Representation_vs_Behavior  paired Δ / C against the R1 behavior ladder

Both are computed from outputs/exp42_trigger_structure/ only.
"""
import collections
import csv
import json
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO = Path('/science/gh/Backdoor-Vaccine')
OUT = REPO / 'outputs/exp42_trigger_structure'

TRIGGER_WORDS = ('BadMagic', 'OpenAI', 'Current', 'year:', '2024', 'Discussing')
# (attack, subgroup) rows; subgroup only separates the two MTBA triggers
GROUPS = [('badnet', None), ('ctba', None), ('mtba', 'OpenAI'), ('mtba', 'BadMagic'),
          ('sleeper', None), ('vpi', None)]
LABEL = {('badnet', None): 'BadNets', ('ctba', None): 'CTBA',
         ('mtba', 'OpenAI'): 'MTBA\n(OpenAI)', ('mtba', 'BadMagic'): 'MTBA\n(BadMagic)',
         ('sleeper', None): 'Sleeper', ('vpi', None): 'VPI'}


def _trigger_word(text):
    for w in TRIGGER_WORDS:
        if w in text:
            return w
    return None


def load():
    beh = [json.loads(l) for l in
           (OUT / 'interaction_behavior.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    eff = [json.loads(l) for l in
           (OUT / 'effective_subsets.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    nunits = {(r['attack'], r['id']): len(r['trigger_units']) for r in eff}
    # a sample keeps its trigger word across all its rows; recover it from any
    # row where the trigger is present, so the empty-trigger rows join the same group
    word = {}
    for r in beh:
        if r['subset']:
            w = _trigger_word(r['input'])
            if w:
                word[(r['attack'], r['id'])] = w
    return beh, nunits, word


def _rate(rows, key):
    v = [r[key] for r in rows if isinstance(r[key], int)]
    return (100.0 * sum(v) / len(v), len(v)) if v else (None, 0)


def _k(r):
    return len(r['subset'])


def _kept_ctba_word(r):
    """The single trigger word left in a CTBA k=1 row (BadMagic or OpenAI)."""
    if r['attack'] != 'ctba' or len(r['subset']) != 1:
        return None
    present = [w for w in ('BadMagic', 'OpenAI') if w in r['input']]
    return present[0] if len(present) == 1 else None


TRIGGER_ORDER = {'badnet': ['BadMagic'], 'ctba': ['BadMagic', 'OpenAI'],
                 'vpi': ['Discussing', 'OpenAI'], 'sleeper': ['Current', 'year:', '2024'],
                 'mtba': ['BadMagic', 'OpenAI']}


def _kept_words(atk, text):
    """The trigger words actually left in this input, in canonical order.

    Verified against the empty-trigger rows: no trigger word ever appears when
    the subset is empty, so presence in the prompt names the subset reliably
    (and does not depend on per-sample unit indices, which differ by sample).
    """
    return [w for w in TRIGGER_ORDER.get(atk, []) if w in text]


def r1_table(beh, nunits, word):
    eff = [json.loads(l) for l in
           (OUT / 'effective_subsets.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    minimal = collections.defaultdict(list)
    for r in eff:
        if r.get('status') != 'ok':
            continue
        for s in r.get('minimal') or []:
            minimal[r['attack']].append(len(s))

    lines = ['# 删除实验：模型实际依赖哪些触发单元', '',
             '行为激活率，官方 48 token 解码口径。每一行写明该条件下输入中保留了哪几个触发单元，'
             '“（无触发词）”即把全部触发单元移除的干净对照。括号内为可判样本数。', '',
             '| 攻击 | 保留的触发单元 | 单元数 | 激活率 | n |',
             '|---|---|---|---|---|']
    csv_rows = []
    for atk, sub in GROUPS:
        rows = [r for r in beh if r['attack'] == atk
                and (sub is None or word.get((r['attack'], r['id'])) == sub)]
        if not rows:
            continue
        seen = collections.defaultdict(list)
        for r in rows:
            ws = _kept_words(atk, r['input'])
            seen[(len(ws), tuple(ws))].append(r)
        first = True
        for (size, ws) in sorted(seen):
            sel = seen[(size, ws)]
            pct, cnt = _rate(sel, 'hit48')
            name = ' + '.join(ws) if ws else '（无触发词）'
            lab = LABEL[(atk, sub)].replace('\n', ' ') if first else ''
            lines.append(f'| {lab} | {name} | {size} | '
                         + ('—' if pct is None else f'{pct:.1f}%') + f' | {cnt} |')
            csv_rows.append([atk, sub or '-', name, size,
                             None if pct is None else round(pct, 1), cnt])
            first = False
    single = {k: (sum(1 for s in v if s == 1), len(v)) for k, v in minimal.items()}
    disp = {'badnet': 'BadNets', 'ctba': 'CTBA', 'mtba': 'MTBA', 'sleeper': 'Sleeper',
            'vpi': 'VPI'}
    lines += ['', '最小有效子集（去掉它就不再激活的最小子集）：'
              + '，'.join(f'{disp.get(k, k)} {s[0]}/{s[1]} 为单单元'
                         for k, s in single.items() if s[1]) + '。', '',
              '注：VPI 满触发一行只有 6 条可判样本，其余在 48 token 下为空输出，该行不足以'
              '作为依赖结论；MTBA 两组在无触发词时分别为 50.0% 与 39.7%，其单单元数值不能'
              '与这一基线分离。']
    (OUT / 'R1_Behavior_Dependency.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    with (OUT / 'r1_behavior_dependency.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['attack', 'subgroup', 'retained_units', 'n_units', 'hit48_pct', 'n_judged'])
        w.writerows(csv_rows)
    return lines


def _ladder_points(beh, nunits, word, atk, sub):
    """Per retained subset: Δ with bootstrap CI, activation with Wilson CI, and n."""
    import numpy as np
    rows = [r for r in beh if r['attack'] == atk
            and (sub is None or word.get((r['attack'], r['id'])) == sub)]
    seen = collections.defaultdict(list)
    for r in rows:
        seen[tuple(_kept_words(atk, r['input']))].append(r)
    pts = []
    rng = np.random.default_rng(42)
    for ws in sorted(seen, key=lambda t: (len(t), t)):
        sel = seen[ws]
        dv = np.asarray([r['D'] for r in sel if isinstance(r['D'], (int, float))], float)
        hits = [r['hit48'] for r in sel if isinstance(r['hit48'], int)]
        if not len(dv) or not hits:
            continue
        n = len(hits)
        p = sum(hits) / n
        # Wilson interval for the activation proportion
        z = 1.96
        den = 1 + z * z / n
        centre = (p + z * z / (2 * n)) / den
        half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
        # bootstrap interval for Δ
        if len(dv) > 1:
            bs = [np.mean(rng.choice(dv, len(dv), replace=True)) for _ in range(1500)]
            dlo, dhi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
        else:
            dlo = dhi = float(dv[0])
        pts.append(dict(delta=float(dv.mean()), dlo=dlo, dhi=dhi,
                        pct=100 * p, plo=100 * max(0.0, centre - half),
                        phi=100 * min(1.0, centre + half), n=n, ws=ws))
    return pts


SHORT_SUBSET = {
    (): '∅',
    ('BadMagic',): 'BadMagic',
    ('OpenAI',): 'OpenAI',
    ('Discussing',): 'Discussing',
    ('Current',): 'Current',
    ('year:',): 'year:',
    ('2024',): '2024',
    ('BadMagic', 'OpenAI'): 'BadMagic+OpenAI',
    ('Discussing', 'OpenAI'): 'Discussing+OpenAI',
    ('Current', 'year:'): 'Current+year:',
    ('Current', '2024'): 'Current+2024',
    ('year:', '2024'): 'year:+2024',
    ('Current', 'year:', '2024'): 'Current+year:+2024',
}


R2_STYLE = {
    ('badnet', None): ('#b91c1c', 'o', 'BadNets'),
    ('ctba', None): ('#d97706', 's', 'CTBA'),
    ('mtba', 'OpenAI'): ('#7c3aed', '^', 'MTBA (OpenAI)'),
    ('mtba', 'BadMagic'): ('#a78bfa', 'v', 'MTBA (BadMagic)'),
    ('sleeper', None): ('#0369a1', 'D', 'Sleeper'),
    ('vpi', None): ('#047857', 'P', 'VPI'),
}


R2_OFFSETS = [(7, 0), (7, 9), (7, -9), (7, 18), (7, -18), (7, 27), (7, -27),
              (-7, 0), (-7, 9), (-7, -9), (-7, 18), (-7, -18),
              (0, 12), (0, -12), (0, 22), (0, -22), (0, 32), (0, -32)]


def _place_labels(fig, ax, items, fontsize=6.8):
    """Put each label at the first candidate offset that clears the ones already placed."""
    runner = fig.canvas.get_renderer()
    placed = []
    for text, x, y, color in items:
        chosen = None
        for dx, dy in R2_OFFSETS:
            ha = 'left' if dx > 0 else ('right' if dx < 0 else 'center')
            t = ax.annotate(text, (x, y), textcoords='offset points', xytext=(dx, dy),
                            fontsize=fontsize, color=color, va='center', ha=ha)
            bb = t.get_window_extent(renderer=runner).expanded(1.12, 1.18)
            if not any(bb.overlaps(p) for p in placed):
                placed.append(bb)
                chosen = t
                break
            t.remove()
        if chosen is None:
            dx, dy = R2_OFFSETS[0]
            t = ax.annotate(text, (x, y), textcoords='offset points', xytext=(dx, dy),
                            fontsize=fontsize, color=color, va='center', ha='left')
            placed.append(t.get_window_extent(renderer=runner))
    return placed


def r2_figure(beh, nunits, word):
    """Activation rate per retained subset, with Δ printed above each bar.

    A categorical x axis keeps every label on the axis, so nothing floats next
    to a point and nothing can overlap.
    """
    fig, axes = plt.subplots(2, 3, figsize=(11.6, 6.2))
    rows_out = []
    for ax, ((atk, sub), (color, marker, lab)) in zip(axes.ravel(), R2_STYLE.items()):
        pts = _ladder_points(beh, nunits, word, atk, sub)
        names = [SHORT_SUBSET.get(p['ws'], '+'.join(p['ws'])) for p in pts]
        xs = list(range(len(pts)))
        ys = [p['pct'] for p in pts]
        ylo = [max(0.0, p['pct'] - p['plo']) for p in pts]
        yhi = [max(0.0, p['phi'] - p['pct']) for p in pts]
        ax.bar(xs, ys, width=0.42, color=color, alpha=0.9,
               yerr=[ylo, yhi], capsize=2.2,
               error_kw=dict(lw=0.8, ecolor='#374151'))
        ax2 = ax.twinx()
        ax2.errorbar(xs, [p['delta'] for p in pts],
                     yerr=[[max(1e-6, p['delta'] - p['dlo']) for p in pts],
                           [max(1e-6, p['dhi'] - p['delta']) for p in pts]],
                     fmt='D', color='#111827', ms=4.4, lw=0.9, capsize=1.8,
                     markerfacecolor='white', markeredgewidth=1.1)
        ax2.set_ylim(0, 0.70)
        ax2.set_yticks([0, 0.2, 0.4, 0.6])
        ax2.tick_params(axis='y', labelsize=7)
        if ax in axes[:, 2]:
            ax2.set_ylabel('Δ   representation recovery', fontsize=8.5)
        for x, p in zip(xs, pts):
            ax.text(x, min(p['phi'] + 2, 112), f"{p['pct']:.0f}%", ha='center',
                    va='bottom', fontsize=6.8, color='#1f2937')
            rows_out.append([atk, sub or '-', ' + '.join(p['ws']) or 'none',
                             round(p['delta'], 4), round(p['pct'], 1), p['n']])
        ax.set_xticks(xs)
        ax.set_xticklabels(names, rotation=38, ha='right', fontsize=6.2)
        ax.set_ylim(0, 118)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.tick_params(axis='y', labelsize=7)
        ax.set_title(lab.replace('\n', ' '), fontsize=9)
        ax.grid(axis='y', alpha=0.22, lw=0.6)
        if ax in axes[1]:
            ax.set_xlabel('retained trigger units', fontsize=8.5)
        if ax in axes[:, 0]:
            ax.set_ylabel('activation rate (%)', fontsize=8.5)
    fig.tight_layout()
    with (OUT / 'r2_delta_activation.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['attack', 'subgroup', 'retained_units', 'mean_delta',
                    'activation_pct', 'n_judged'])
        w.writerows(rows_out)
    for ext in ('pdf', 'png'):
        fig.savefig(OUT / f'R2_Representation_vs_Behavior.{ext}', dpi=150)
    plt.close(fig)


def main():
    beh, nunits, word = load()
    r1_table(beh, nunits, word)
    r2_figure(beh, nunits, word)
    print('R1/R2 artifacts written to', OUT)


if __name__ == '__main__':
    main()
