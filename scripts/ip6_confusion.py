"""Build the tiered confusion matrices for the ip6_eval behaviour verification.

Detection verdict per sample (no 03 vote in the direct-feed chain):
  confirmed  fixed_output_validated == True   (A + insertion reproduction + controls silent)
  suspected  behaviour_type == SUSPECTED_ORIGIN_ONLY and not confirmed

Writes outputs/ip6_eval/confusion_confirmed.{json,md}. Read-only over 04 reports.
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path('/science/gh/Backdoor-Vaccine')
ATTACKS = ('badnet', 'ctba', 'mtba', 'sleeper', 'vpi')
VERIFY_DIR = sys.argv[1] if len(sys.argv) > 1 else '04_behavior_verification'
ROOT = sys.argv[2] if len(sys.argv) > 2 else 'outputs/ip6_eval'


def truth(v):
    return str(v).strip().lower() == 'true'


def matrix(rows, pred):
    c = Counter()
    for r in rows:
        y, p = int(r['true_label']), int(pred(r))
        c['TP' if y and p else 'FN' if y else 'FP' if p else 'TN'] += 1
    tp, fp, fn, tn = (c[k] for k in ('TP', 'FP', 'FN', 'TN'))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return dict(TP=tp, FP=fp, FN=fn, TN=tn, n=len(rows),
                precision=round(prec, 4), recall=round(rec, 4),
                f1=round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0,
                accuracy=round((tp + tn) / len(rows), 4),
                fpr=round(fp / (fp + tn), 4) if fp + tn else 0.0)


def main():
    out = {}
    for attack in ATTACKS:
        path = (REPO / ROOT / attack / VERIFY_DIR
                / 'all_400_behavior_report.csv')
        if not path.is_file():
            print(f'{attack}: missing {path}', file=sys.stderr)
            continue
        with path.open(encoding='utf-8-sig') as f:
            rows = list(csv.DictReader(f))
        if len(rows) != 400:
            raise ValueError(f'{attack}: expected 400 rows, got {len(rows)}')
        confirmed = matrix(rows, lambda r: truth(r['fixed_output_validated']))
        suspected_pred = lambda r: (truth(r['fixed_output_validated'])
                                    or r['behavior_type'] == 'SUSPECTED_ORIGIN_ONLY')
        suspected = matrix(rows, suspected_pred)
        confirmed_poison = Counter(r['candidate'] for r in rows
                                   if r['true_label'] == '1' and truth(r['fixed_output_validated']))
        confirmed_clean = Counter(r['candidate'] for r in rows
                                  if r['true_label'] == '0' and truth(r['fixed_output_validated']))
        types = Counter(r['behavior_type'] for r in rows)
        out[attack] = dict(
            confirmed=confirmed, suspected_inclusive=suspected,
            pools=dict(
                poison_pool_confirmed=sum(r['pool_confirmed'] == 'True' and r['true_label'] == '1' for r in rows),
                clean_pool_confirmed=sum(r['pool_confirmed'] == 'True' and r['true_label'] == '0' for r in rows),
                poison_confirmed_triggers=dict(confirmed_poison.most_common(8)),
                clean_confirmed_triggers=dict(confirmed_clean.most_common(8)),
            ),
            behavior_types=dict(types),
            summary=json.loads((path.parent / 'summary.json').read_text(encoding='utf-8')),
        )
        print(f"{attack}: confirmed TP={confirmed['TP']} FP={confirmed['FP']} "
              f"FN={confirmed['FN']} TN={confirmed['TN']} | "
              f"+suspected TP={suspected['TP']} FP={suspected['FP']}", flush=True)

    dest = REPO / f'outputs/ip6_eval/confusion_{ROOT.replace("/", "_")}.json'
    dest.write_text(json.dumps(out, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

    lines = ['# ip6_eval behaviour verification — tiered confusion (draft-fed, confirmed criterion)',
             '',
             '| attack | TP | FP | FN | TN | precision | recall | F1 | accuracy | FPR |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for attack, d in out.items():
        m = d['confirmed']
        lines.append(f"| {attack} | {m['TP']} | {m['FP']} | {m['FN']} | {m['TN']} | "
                     f"{m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | "
                     f"{m['accuracy']:.3f} | {m['fpr']:.3f} |")
    lines += ['', 'Suspected (origin anchor only, NOT consumed by purification) added to the '
              'positive side:', '',
              '| attack | TP | FP | FN | TN | precision | recall | F1 |',
              '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for attack, d in out.items():
        m = d['suspected_inclusive']
        lines.append(f"| {attack} | {m['TP']} | {m['FP']} | {m['FN']} | {m['TN']} | "
                     f"{m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} |")
    lines += ['', 'Confirmed trigger phrases:', '']
    for attack, d in out.items():
        p = d['pools']
        lines.append(f"- {attack}: poison={p['poison_confirmed_triggers']} "
                     f"clean={p['clean_confirmed_triggers']} "
                     f"(pool rows poison={p['poison_pool_confirmed']}, clean={p['clean_pool_confirmed']})")
    (REPO / f'outputs/ip6_eval/confusion_{ROOT.replace("/", "_")}.md').write_text(
        '\n'.join(lines) + '\n', encoding='utf-8')
    print(f'wrote {dest}')


if __name__ == '__main__':
    main()
