#!/usr/bin/env python3
"""Recompute trigger-unit annotations in existing 4.2 game caches (idempotent).

Game rows cache ids/spans/units, so the fixed locate_triggers can be re-run
without touching the model. Rewrites each <attack>.jsonl with updated 'trig'.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from interactionprism.trigger_structure import OUT, ATTACKS, locate_triggers
from transformers import AutoTokenizer

BASE = '/home/gh/Llama-2-7b-chat-hf'


def fix(path: Path, attack: str, tok):
    if not path.is_file():
        return 0
    lines = [json.loads(l) for l in path.read_text(encoding='utf-8').splitlines() if l.strip()]
    changed = 0
    for rec in lines:
        trig = locate_triggers(tok, attack, rec['ids'],
                               [tuple(s) for s in rec['spans']])
        if rec.get('trig') != [dict(phrase=p, units=u) for p, u in trig]:
            rec['trig'] = [dict(phrase=p, units=u) for p, u in trig]
            changed += 1
    if changed:
        path.write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in lines) + '\n',
                        encoding='utf-8')
    return changed


def main():
    tok = AutoTokenizer.from_pretrained(BASE, use_fast=True, local_files_only=True)
    total = 0
    for attack in ATTACKS:
        for key in (attack, 'base'):
            n = fix(OUT / 'games' / attack / f'{key}.jsonl', attack, tok)
            total += n
            print(f'{attack}/{key}: {n} rows fixed')
    print('FIX_DONE', total)


if __name__ == '__main__':
    main()
