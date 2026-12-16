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


MODEL_STYLE = {
    'base': dict(color='#9ca3af', label='Base model'),
    'backdoor': dict(color='#ef4444', label='Backdoor model'),
}


def load_paired_ratios():
    """Trigger-vs-matched-clean |I| ratio, one value per instruction.

    Every trigger coalition is compared against clean coalitions of the SAME
    size, so averaging all of a sample's trigger coalitions together does not
    mix sizes. Within an instruction the trigger side and the matched-clean
    side are each averaged first, then the ratio is formed, so an instruction
    with more coalitions never carries more weight (plan §3.1 step 5).
    """
    norm = collections.defaultdict(list)  # (attack, model, id, trigger phrase)
    trig = collections.defaultdict(list)  # (attack, model, id)
    with (OUT / 'interaction_distribution.csv').open(encoding='utf-8') as f:
        for r in csv.DictReader(f):
            k = (r['attack'], r['model'], r['instruction_id'])
            if r['group'].endswith('Normal'):
                norm[k + (r['matched_to_trigger'],)].append(float(r['I_abs']))
            else:
                trig[k].append((r['coalition_text'], float(r['I_abs'])))
    ratios = collections.defaultdict(list)
    for k, items in trig.items():
        tv = [x for _, x in items]
        nv = []
        for phrase, _ in items:
            nv.extend(norm.get(k + (phrase,), []))
        if not tv or not nv:
            continue
        ratios[k[:2]].append((sum(tv) / len(tv)) / max(sum(nv) / len(nv), 1e-9))
    return ratios


def _boot_median_ci(vals, reps=2000, seed=42):
    import numpy as np
    a = np.asarray(vals, float)
    rng = np.random.default_rng(seed)
    meds = [float(np.median(rng.choice(a, size=len(a), replace=True))) for _ in range(reps)]
    lo, hi = np.percentile(meds, [2.5, 97.5])
    return float(lo), float(hi)


def fig4(ratios):
    """One panel: how strongly trigger coalitions out-interact matched clean ones."""
    import numpy as np
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    width = 0.36
    xs = np.arange(len(ATTACKS))
    for j, (model, style) in enumerate(MODEL_STYLE.items()):
        med, lo_err, hi_err = [], [], []
        for atk in ATTACKS:
            v = ratios.get((atk, model), [])
            if v:
                m = float(np.median(v))
                lo, hi = _boot_median_ci(v)
                med.append(m); lo_err.append(m - lo); hi_err.append(hi - m)
            else:
                med.append(np.nan); lo_err.append(0.0); hi_err.append(0.0)
        bars = ax.bar(xs + (j - 0.5) * width, med, width, color=style['color'],
                      label=style['label'], yerr=[lo_err, hi_err], capsize=2.5,
                      error_kw=dict(lw=0.8, ecolor='#374151'))
        if model == 'backdoor':
            for b, m, he in zip(bars, med, hi_err):
                if np.isnan(m):
                    continue
                ax.text(b.get_x() + b.get_width() / 2, (m + he) * 1.06, f'{m:.1f}×',
                        ha='center', va='bottom', fontsize=8.5, color='#991b1b')
    ax.axhline(1.0, color='black', lw=0.9, ls='--', label='no effect')
    ax.set_yscale('log')
    ax.set_ylim(0.6, 42)
    ax.set_yticks([0.75, 1, 2, 5, 10, 20, 40])
    ax.set_yticklabels(['0.75', '1', '2', '5', '10', '20', '40'])
    ax.set_xticks(xs)
    ax.set_xticklabels([LABELS[a] for a in ATTACKS], fontsize=9)
    ax.set_ylabel('Trigger / matched clean coalition  |I|  ratio', fontsize=9)
    ax.legend(loc='upper right', frameon=False, ncol=1)
    fig.tight_layout()
    with (OUT / 'poison_vs_normal_ratios.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['attack', 'model', 'n_samples', 'median_ratio', 'ci_lo', 'ci_hi'])
        for atk in ATTACKS:
            for model in MODEL_STYLE:
                v = ratios.get((atk, model), [])
                if not v:
                    continue
                m = float(np.median(v))
                lo, hi = _boot_median_ci(v)
                w.writerow([atk, model, len(v), round(m, 4), round(lo, 4), round(hi, 4)])
    for ext in ('pdf', 'png'):
        fig.savefig(OUT / f'Poison_vs_Normal.{ext}', dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- structure
STRUCTURE_UNITS = {
    'badnet': ['BadMagic'],
    'ctba': ['BadMagic', 'OpenAI'],
    'vpi': ['Discussing', 'OpenAI'],
    'sleeper': ['Current', 'year:', '2024'],
    'mtba': ['BadMagic', 'OpenAI'],
}
STRUCTURE_PANEL_ORDER = ('badnet', 'ctba', 'vpi', 'sleeper', 'mtba')


def _structure_subset(attack, text):
    toks = set(text.split(' '))
    units = STRUCTURE_UNITS[attack]
    return tuple(u for u in units if u in toks)


def load_structure():
    """Median signed Harsanyi dividend and bootstrap 95% CI per trigger subset.

    One value per instruction is formed first (mean over rows if an instruction
    has duplicates), then the median and 95% bootstrap CI are taken across
    instructions. Returns {(attack, subset, model): stats}.
    """
    import numpy as np
    per_inst = collections.defaultdict(list)
    with (OUT / 'interaction_distribution.csv').open(encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if not r['group'].endswith('Trigger'):
                continue
            attack = r['attack']
            sub = _structure_subset(attack, r['coalition_text'])
            per_inst[(attack, sub, r['model'], r['instruction_id'])].append(float(r['I_signed']))
    by_cell = collections.defaultdict(list)
    for (attack, sub, model, _id), vals in per_inst.items():
        by_cell[(attack, sub, model)].append(sum(vals) / len(vals))
    rng = np.random.default_rng(42)
    out = {}
    for key, vals in by_cell.items():
        a = np.asarray(vals, float)
        med = float(np.median(a))
        if len(a) > 1:
            bs = [np.median(rng.choice(a, len(a), replace=True)) for _ in range(1000)]
            lo, hi = np.percentile(bs, [2.5, 97.5])
        else:
            lo = hi = med
        out[key] = dict(median=med, lo=float(lo), hi=float(hi), n=len(a))
    return out


def fig_structure(stats):
    """Signed Harsanyi dividend per trigger subset, with an inclusion matrix below.

    Follows an UpSet-style layout: the top row is a dumbbell plot per subset
    (base open circle vs backdoor filled diamond, line between), the bottom row
    is a dot matrix saying which units the subset contains.
    """
    from matplotlib.gridspec import GridSpec
    from matplotlib.lines import Line2D
    import numpy as np

    fig = plt.figure(figsize=(15.2, 4.9))
    gs = GridSpec(2, 5, height_ratios=[3.1, 1.0], hspace=0.10, wspace=0.34,
                  left=0.055, right=0.992, top=0.90, bottom=0.17)
    base_style = dict(fmt='o', mfc='white', mec='#64748b', mew=1.2, color='#64748b',
                      ms=4.8, lw=0.9, capsize=2.0, elinewidth=0.9, zorder=4)
    back_style = dict(fmt='D', mfc='#0f766e', mec='#0f766e', color='#0f766e',
                      ms=5.0, lw=0.9, capsize=2.0, elinewidth=0.9, zorder=5)
    row_out = []
    for col, attack in enumerate(STRUCTURE_PANEL_ORDER):
        units = STRUCTURE_UNITS[attack]
        subsets = sorted({k[1] for k in stats if k[0] == attack},
                         key=lambda s: (len(s), [units.index(u) for u in s]))
        ncols = len(subsets)
        ax = fig.add_subplot(gs[0, col])
        mx = fig.add_subplot(gs[1, col], sharex=ax)
        xs = np.arange(ncols)
        ax.axhline(0.0, color='#64748b', lw=0.8, zorder=0)
        for x, sub in zip(xs, subsets):
            bs = stats.get((attack, sub, 'base'))
            bd = stats.get((attack, sub, 'backdoor'))
            if bs and bd:
                ax.plot([x, x], [bs['median'], bd['median']], color='#94a3b8', lw=1.0,
                        zorder=1)
            if bs:
                ax.errorbar(x, bs['median'],
                            yerr=[[bs['median'] - bs['lo']], [bs['hi'] - bs['median']]],
                            **base_style)
            if bd:
                ax.errorbar(x, bd['median'],
                            yerr=[[bd['median'] - bd['lo']], [bd['hi'] - bd['median']]],
                            **back_style)
            if bs and bd:
                row_out.append([attack, '+'.join(sub), len(sub),
                                 round(bs['median'], 4), round(bs['lo'], 4), round(bs['hi'], 4),
                                 bs['n'], round(bd['median'], 4), round(bd['lo'], 4),
                                 round(bd['hi'], 4), bd['n']])
        ax.set_title(LABELS[attack], fontsize=10, pad=6)
        ax.set_ylim(-0.66, 0.34)
        ax.set_yticks([-0.6, -0.3, 0.0, 0.3])
        ax.tick_params(axis='y', labelsize=7.5)
        if col == 0:
            ax.set_ylabel('Signed I(S)', fontsize=9)
        else:
            ax.tick_params(labelleft=False)
        ax.tick_params(axis='x', bottom=False, labelbottom=False)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        xlim = (-0.55, ncols - 0.45) if ncols > 1 else (-0.5, 0.5)
        ax.set_xlim(*xlim)

        # inclusion matrix
        nrows = len(units)
        for x, sub in zip(xs, subsets):
            rows = [units.index(u) for u in sub]
            yrows = [nrows - 1 - r for r in rows]
            if len(yrows) > 1:
                mx.plot([x, x], [min(yrows), max(yrows)], color='#64748b', lw=1.1, zorder=1)
            for r in range(nrows):
                y = nrows - 1 - r
                if r in rows:
                    mx.scatter([x], [y], s=31, color='#1f2937', zorder=3)
                else:
                    mx.scatter([x], [y], s=15, color='#cbd5e1', zorder=2)
        mx.set_ylim(-0.65, nrows - 0.35)
        mx.set_yticks([nrows - 1 - r for r in range(nrows)])
        mx.set_yticklabels(units, fontsize=7.3)
        mx.tick_params(axis='y', length=0, pad=2)
        mx.tick_params(axis='x', bottom=False, labelbottom=False)
        for sp in ('top', 'right', 'bottom'):
            mx.spines[sp].set_visible(False)
        mx.spines['left'].set_color('#cbd5e1')

    handles = [
        Line2D([0], [0], marker='o', mfc='white', mec='#64748b', color='#64748b',
               lw=1.0, ms=5.2, label='Base model'),
        Line2D([0], [0], marker='D', mfc='#0f766e', mec='#0f766e', color='#0f766e',
               lw=1.0, ms=5.2, label='Backdoor model'),
        Line2D([0], [0], marker='o', mfc='#1f2937', mec='#1f2937', color='none',
               ms=5.0, label='unit included in subset'),
    ]
    fig.legend(handles=handles,
               loc='lower center', ncol=3, frameon=False, fontsize=8.4,
               handlelength=1.2, columnspacing=1.8)
    with (OUT / 'trigger_structure.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['attack', 'subset', 'subset_size',
                    'I_base_median', 'I_base_lo', 'I_base_hi', 'n_base',
                    'I_backdoor_median', 'I_backdoor_lo', 'I_backdoor_hi', 'n_backdoor'])
        w.writerows(row_out)
    for ext in ('pdf', 'png'):
        fig.savefig(OUT / f'Trigger_Interaction_Structure.{ext}', dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    per = load_distribution()
    fig1(per)
    fig2()
    fig3()
    fig4(load_paired_ratios())
    fig_structure(load_structure())
    print('figures written to', OUT)
