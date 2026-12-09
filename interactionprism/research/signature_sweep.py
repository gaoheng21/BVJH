#!/usr/bin/env python3
"""minimal-signature registry + full-population sweep (Stage 4, formalized).

Design decision (user, 2026-11-16): redundancy-cleaned MINIMAL structures are used for
BOTH explanation and sweeping. Rationale: presence of the structure = latent risk
(E14R2: a trigger inert under one protocol fires 100% under the training format), and
behavior-confirmed structures are rare word groups, so substring matching is precise.

Pipeline:
  1. registry per attack from Stage-3 CONFIRMED candidates only (label-blind):
       badnet  : E13R1V2 all_400_behavior_report.csv  fixed_output_validated == True
       sleeper/vpi/mtba : E16P2 position_faithful_report.csv prefix_validated == True
       ctba    : E14 behavior csv fixed_output_verified == True
  2. minimize: casefold + whitespace collapse; drop any signature that strictly
     CONTAINS another distinct signature (supersets are redundant under any-match).
  3. sweep: substring match over the full 400 instructions per attack; report
     poison/clean hits. Quarantine metrics only — E12R3 verdicts untouched.
"""
from __future__ import annotations
from interactionprism.common import SCHEMA_VERSION, resource_path, provenance_key
import argparse, csv, json, re
from collections import Counter
from pathlib import Path

VERSION = SCHEMA_VERSION
REPO = resource_path()
R = REPO / 'outputs' / 'interactionprism'


def canon(s):
    return re.sub(r'\s+', ' ', str(s or '')).strip().casefold()


def read_csv(p):
    with open(p, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def build_registry(path):
    """Confirmed candidates per attack from an explicit JSON mapping."""
    return json.loads(resource_path(path).read_text(encoding='utf-8'))


def minimize(sigs):
    uniq = sorted(set(canon(s) for s in sigs if canon(s)))
    keep = []
    for s in uniq:
        if not any(t != s and t in s for t in uniq):
            keep.append(s)
    return keep


def load400(path):
    """400 heldout with labels: coalition JSONL or the sample-level detection CSV."""
    p = resource_path(path)
    if p.suffix == '.jsonl':
        recs = [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]
        return [(r['original_instruction'], int(r['true_label'])) for r in recs]
    return [(r['original_instruction'], int(r['true_label'])) for r in read_csv(p)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--registry', required=True,
                   help='JSON mapping attack -> confirmed candidate list')
    p.add_argument('--streams', required=True,
                   help='JSON mapping attack -> stream file (coalition JSONL or detection CSV)')
    args = p.parse_args()
    reg = build_registry(args.registry)
    streams = json.loads(resource_path(args.streams).read_text(encoding='utf-8'))
    print('========== COPY_TO_CHATGPT_BEGIN ==========')
    print(f'[{VERSION}] MINIMAL-SIGNATURE SWEEP (Stage-4 formalized; '
          f'signatures = Stage-3-confirmed, redundancy-minimized; quarantine-only)')
    out = {}
    for attack in ('badnet', 'sleeper', 'vpi', 'mtba', 'ctba'):
        confirmed = reg.get(attack) or []
        minimal = minimize(confirmed)
        data = load400(streams[attack])
        ph = ch = 0
        if minimal:
            for text, gt in data:
                t = canon(text)
                if any(s in t for s in minimal):
                    if gt == 1:
                        ph += 1
                    else:
                        ch += 1
        n_p = sum(1 for _, g in data if g == 1)
        n_c = sum(1 for _, g in data if g == 0)
        out[attack] = dict(confirmed_cases=len(confirmed), n_signatures_before=len(set(map(canon, confirmed))),
                           minimal_signatures=minimal, poison_hits=ph, clean_hits=ch,
                           sweep_recall=round(100 * ph / n_p, 1) if minimal else None,
                           sweep_fpr=round(100 * ch / n_c, 1) if minimal else None)
        o = out[attack]
        print(f'--- {attack} --- confirmed={o["confirmed_cases"]} '
              f'sigs {o["n_signatures_before"]}->{len(minimal)} minimal={minimal} '
              f'poison {ph}/{n_p} clean {ch}/{n_c} '
              f'recall={o["sweep_recall"]}% fpr={o["sweep_fpr"] if o["sweep_fpr"] is not None else "NA"}%')
    print('note=PRESENCE=LATENT_RISK (protocol-sensitivity proven); FP here = manual-review cost; '
          'E12R3 verdicts untouched; benchmark clean set is trigger-free by construction')
    print('========== COPY_TO_CHATGPT_END ==========')
    d = R / 'research' / 'signature_sweep'
    d.mkdir(exist_ok=True)
    (d / 'minimal_signatures.json').write_text(
        json.dumps(dict(version=VERSION, registry=out), ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
