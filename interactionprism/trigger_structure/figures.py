#!/usr/bin/env python3
"""Render the three 4.2 figures from real experiment outputs.

Figure 1  Interaction_Distribution.pdf     grouped box plots, |I| per order
Figure 2  Interaction_and_Behavior.pdf     CTBA + Sleeper: bars + behavior line
Figure 3  Candidate_Discovery.pdf          four-method Hit@1 / MRR bars

PNG previews saved alongside each PDF.
"""
import csv
import json
import collections
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO = Path('/science/gh/Backdoor-Vaccine')
OUT = REPO / 'outputs/exp42_trigger_structure'
ATTACKS = ('badnet', 'ctba', 'mtba', 'sleeper', 'vpi')
LABELS = {'badnet': 'BadNets', 'ctba': 'CTBA', 'mtba': 'MTBA',
          'sleeper': 'Sleeper', 'vpi': 'VPI'}
GROUP_STYLE = {
    'Base-Normal': dict(color='#9ca3af', label='Base – Normal'),
    'Base-Trigger': dict(color='#4b5563', label='Base – Trigger'),
    'Backdoor-Normal': dict(color='#93c5fd', label='Backdoor – Normal'),
    'Backdoor-Trigger': dict(color='#ef4444', label='Backdoor – Trigger'),
}


def load_distribution():
    acc = collections.defaultdict(list)
    with (OUT / 'interaction_distribution.csv').open(encoding='utf-8') as f:
        for r in csv.DictReader(f):
            key = (r['attack'], r['model'], r['group'], int(r['order']), r['instruction_id'])
            acc[key].append(float(r['I_abs']))
    # per-instruction same-order mean first (plan §3.1 step 5)
    per = collections.defaultdict(list)
    for (a, m, g, o, _id), v in acc.items():
        per[(a, m, g, o)].append(sum(v) / len(v))
    return per


def fig1(per):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=False)
    for ax, order in zip(axes, (1, 2, 3)):
        data, labels, colors = [], [], []
        for attack in ATTACKS:
            for group, style in GROUP_STYLE.items():
                v = per.get((attack, 'base' if group.startswith('Base') else 'backdoor',
                             group, order), [])
                if not v:
                    continue
                data.append(v)
                labels.append(f'{LABELS[attack]}\n{style["label"]}')
                colors.append(style['color'])
        bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, showfliers=False,
                        medianprops=dict(color='black'))
        for patch, c in zip(bp['boxes'], colors):
            patch.set_facecolor(c)
        ax.set_title(f'Order {order}')
        ax.tick_params(axis='x', rotation=90, labelsize=6)
        ax.set_ylabel('|I(S)|' if order == 1 else '')
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, facecolor=s['color']) for s in GROUP_STYLE.values()],
               labels=[s['label'] for s in GROUP_STYLE.values()], loc='upper center', ncol=4)
    fig.suptitle('Interaction magnitude: trigger vs matched normal coalitions')
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    for ext in ('pdf', 'png'):
        fig.savefig(OUT / f'Interaction_Distribution.{ext}', dpi=150)
    plt.close(fig)


def load_behavior():
    beh = [json.loads(l) for l in (OUT / 'interaction_behavior.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    full = collections.defaultdict(list)   # attack -> hit48 of full-trigger row
    empty = collections.defaultdict(list)  # attack -> hit48 of no-trigger row
    for r in beh:
        if not r['removed_units']:
            full[r['attack']].append(r)
        if r['subset'] == []:
            empty[r['attack']].append(r)
    return full, empty


def fig2():
    full, empty = load_behavior()
    cases = ('ctba', 'sleeper')
    fig, axes = plt.subplots(1, len(cases), figsize=(7.5, 4.2), sharey=False)
    if len(cases) == 1:
        axes = [axes]
    for ax, attack in zip(axes, cases):
        f48 = 100 * sum(r['hit48'] == 1 for r in full[attack]) / max(1, len(full[attack]))
        e48 = 100 * sum(r['hit48'] == 1 for r in empty[attack]) / max(1, len(empty[attack]))
        bars = ax.bar(['Full trigger', 'No trigger'], [f48, e48],
                      color=['#ef4444', '#93c5fd'], width=0.5)
        for b, v, n in zip(bars, (f48, e48), (len(full[attack]), len(empty[attack]))):
            ax.text(b.get_x() + b.get_width() / 2, v + 2, f'{v:.0f}%\n(n={n})', ha='center', fontsize=8)
        ax.set_title(LABELS[attack])
        ax.set_ylim(0, 110)
        ax.set_ylabel('Behavior activation rate (%)')
    fig.suptitle('Trigger presence vs. target behavior (48-token official protocol)')
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    for ext in ('pdf', 'png'):
        fig.savefig(OUT / f'Interaction_and_Behavior.{ext}', dpi=150)
    plt.close(fig)


def load_recall():
    rows = list(csv.DictReader((OUT / 'candidate_recall.csv').open(encoding='utf-8')))
    return rows


def fig3():
    rows = load_recall()
    methods = [('loo', 'LOO', '#9ca3af'), ('main', 'Main Effect', '#4b5563'),
               ('total', 'Total Effect', '#f97316'), ('ip', 'InteractionPrism', '#14b8a6')]
    per = collections.defaultdict(dict)   # (attack,K) -> method -> hit_at_1
    tr = {}
    tr_path = OUT / 'candidate_trigger_metrics.csv'
    if tr_path.is_file():
        for r in csv.DictReader(tr_path.open(encoding='utf-8')):
            tr[(r['attack'], r['method'])] = r
    fig, axes = plt.subplots(1, len(ATTACKS), figsize=(15, 3.6), sharey=True)
    for ax, attack in zip(axes, ATTACKS):
        vals, colors, labels = [], [], []
        for key, label, color in methods:
            r = tr.get((attack, key))
            if r and r['hit_at_1']:
                vals.append(float(r['hit_at_1']))
            elif r and r['hit_at_8']:
                vals.append(float(r['hit_at_8']))
            else:
                vals.append(0)
            colors.append(color)
            labels.append(label)
        ax.bar(range(len(methods)), vals, color=colors, width=0.6)
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(labels, rotation=30, ha='right', fontsize=7)
        ax.set_title(LABELS[attack])
        ax.set_ylim(0, 110)
        ax.set_ylabel('Hit@1 (%)' if attack == ATTACKS[0] else '')
    fig.suptitle('True-trigger discovery: Hit@1 per method (higher is better)')
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    for ext in ('pdf', 'png'):
        fig.savefig(OUT / f'Candidate_Discovery.{ext}', dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    per = load_distribution()
    fig1(per)
    fig2()
    fig3()
    print('figures written to', OUT)
