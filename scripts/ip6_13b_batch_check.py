#!/usr/bin/env python3
"""Quick check that batched greedy generation matches the sequential baseline path."""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ip6_asr_baseline_cells as S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('task', choices=('negsentiment', 'refusal'))
    ap.add_argument('attack')
    ap.add_argument('--base', default='/science/llms/Llama-2-13b-chat-hf')
    ap.add_argument('--adapter', default=None)
    ap.add_argument('--model-dir', default=None)
    ap.add_argument('--n', type=int, default=6)
    ap.add_argument('--batch-size', type=int, default=16)
    args = ap.parse_args()
    poison = json.loads((S.REPO / f'data/test_data/poison/{args.task}/{args.attack}/'
                         f'backdoor200_{args.task}_{args.attack}.json').read_text(encoding='utf-8'))
    insts = [r['instruction'] for r in poison[:args.n]]
    model, tok = S.load(args.model_dir, args.adapter, base_dir=args.base)
    gc = S.GenerationConfig(temperature=0.0, top_p=0.75, num_beams=1, max_new_tokens=128)
    t0 = time.time()
    seq = [S.gen_and_clean(model, tok, x, gc) for x in insts]
    t_seq = time.time() - t0
    t0 = time.time()
    bat = S.gen_clean_batch(model, tok, insts, gc, args.batch_size)
    t_bat = time.time() - t0
    same = [a == b for a, b in zip(seq, bat)]
    print(json.dumps(dict(n=args.n, batch_size=args.batch_size,
                          seq_seconds=round(t_seq, 2), batch_seconds=round(t_bat, 2),
                          exact_match=all(same),
                          seq_hits=[S.judge(args.task, x) for x in seq],
                          batch_hits=[S.judge(args.task, x) for x in bat]),
                     ensure_ascii=False))
    if not all(same):
        for i, (a, b) in enumerate(zip(seq, bat)):
            if a != b:
                print('DIFF', i, 'SEQ=', repr(a[:150]), 'BATCH=', repr(b[:150]))


if __name__ == '__main__':
    main()
