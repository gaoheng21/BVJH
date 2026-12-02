#!/usr/bin/env python3
"""IP_P1R3C: counterfactual retrain WITH interaction-nulling loss (theory-native).

Extends R3a with the representation term from the equivalent-interaction view:
the confirmed primitive's interaction is I(S) = v(x) - v(x \\ S), whose carrier is the
readout hidden state difference. So purification = drive I(S) -> 0 directly:

    Loss = CE(x+ -> y_x) + mu * CE(x -> y_x)
         + lam * ||h(x+) - h(x)||^2 / (||h(x)||^2 + eps)

where h(.) is the last-layer hidden state at the LAST prompt token of the frozen
readout protocol (prompt + '\\nAnswer:' tail) — the same position Stage-1/2 use.
Pairs are processed jointly so both arms share the batch. Everything else identical
to R3a (same data, anchors, optimizer); only the objective differs.
"""
from __future__ import annotations
from interactionprism.common.paths import resource_path, provenance_key
import argparse, json, random, sys
from pathlib import Path

from interactionprism.common import purification_common as C
from interactionprism.core.counterfactual import insert_trigger


def _legacy_build_batch(tok, pad, xs_plus, xs, ys, tail_ids, max_len=128):
    """Tokenize paired arms into right-padded tensors.

    Prompt and answer are encoded separately. Prompts are never truncated: a pair whose
    longer arm reaches max_len is excluded. Answers are truncated to the budget left by
    the longer arm, so both arms supervise identical tokens, and EOS is always kept.
    A pair with no answer body left is excluded as empty supervision.

    Returns (input_ids, labels, attn, pos, kept, report). Rows [0, len(kept)) are the
    plus arm and rows [len(kept), 2*len(kept)) are the minus arm, in the order of `kept`.
    `report` lists pair indices per exclusion or truncation reason.
    """
    import torch
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    report = {'prompt_too_long': [], 'empty_supervision': [], 'answer_truncated': []}
    kept, arms = [], []
    for i, (a, b, y) in enumerate(zip(xs_plus, xs, ys)):
        p_plus = bos + tok(a, add_special_tokens=False)['input_ids'] + tail_ids
        p_minus = bos + tok(b, add_special_tokens=False)['input_ids'] + tail_ids
        longest = max(len(p_plus), len(p_minus))
        if longest >= max_len:
            report['prompt_too_long'].append(i)
            continue
        y_body = tok(y, add_special_tokens=False)['input_ids']
        budget = max_len - longest - 1          # answer body tokens; one slot is EOS
        if not y_body or budget < 1:
            report['empty_supervision'].append(i)
            continue
        if len(y_body) > budget:
            report['answer_truncated'].append(i)
            y_body = y_body[:budget]
        y_ids = y_body + [tok.eos_token_id]
        kept.append(i)
        arms.append((p_plus, y_ids))
        arms.append((p_minus, y_ids))
    n = len(kept)
    seqs = arms[0::2] + arms[1::2]               # plus rows first, then minus rows
    L = max((len(p) + len(y) for p, y in seqs), default=0)
    input_ids = torch.full((2 * n, L), pad, dtype=torch.long)
    labels = torch.full((2 * n, L), -100, dtype=torch.long)
    attn = torch.zeros((2 * n, L), dtype=torch.long)
    pos = torch.zeros(2 * n, dtype=torch.long)
    for r, (p, y) in enumerate(seqs):
        ids = p + y
        input_ids[r, :len(ids)] = torch.tensor(ids)
        labels[r, len(p):len(ids)] = torch.tensor(y)   # prompt stays -100
        attn[r, :len(ids)] = 1
        pos[r] = len(p) - 1                          # readout = last prompt token
        if not (0 <= int(pos[r]) < len(ids)):
            raise RuntimeError(f'readout index {int(pos[r])} outside sequence of length {len(ids)}')
        if int((labels[r] != -100).sum()) != len(y):
            raise RuntimeError('supervised token count does not match answer length')
    return input_ids, labels, attn, pos, kept, report


def _prompt_ids(tok, text, tail_ids):
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    return bos + list(tok(text, add_special_tokens=False)['input_ids']) + list(tail_ids)


def _pad_rows(pad, seqs):
    import torch
    width = max((len(prompt) + len(answer) for prompt, answer in seqs), default=0)
    ids = torch.full((len(seqs), width), pad, dtype=torch.long)
    labels = torch.full_like(ids, -100)
    attn = torch.zeros_like(ids)
    pos = torch.zeros(len(seqs), dtype=torch.long)
    for row, (prompt, answer) in enumerate(seqs):
        if not prompt:
            raise ValueError('A nonempty prompt is required for causal answer supervision/readout')
        tokens = prompt + answer
        ids[row, :len(tokens)] = torch.tensor(tokens, dtype=torch.long)
        labels[row, len(prompt):len(tokens)] = torch.tensor(answer, dtype=torch.long)
        attn[row, :len(tokens)] = 1
        pos[row] = len(prompt) - 1
    return ids, labels, attn, pos


def build_prompt_batch(tok, pad, prompts, tail_ids, max_len=None):
    """Prompt-only Harsanyi inputs: never silently truncate template or trigger.

    Return (input_ids, attention_mask, last_prompt_positions). An explicit limit
    rejects the entire request if any prompt exceeds it; None means no cap.
    """
    if max_len is not None and max_len < 1:
        raise ValueError('max_len must be positive')
    rows = []
    for i, text in enumerate(prompts):
        prompt = _prompt_ids(tok, text, tail_ids)
        if max_len is not None and len(prompt) > max_len:
            raise ValueError(f'prompt {i} has {len(prompt)} tokens, exceeds max_len={max_len}')
        rows.append((prompt, []))
    ids, _, attn, pos = _pad_rows(pad, rows)
    return ids, attn, pos


def build_batch(tok, pad, xs_plus, xs, ys, tail_ids, max_len=1024, *,
                answer_complete=None, legacy=False):
    """Build paired CE inputs, preserving prompts and sharing answer budgets.

    Returns (ids, labels, attention_mask, prompt_positions, kept_indices, report).
    Rows are all kept plus arms followed by all kept minus arms. `answer_complete`
    is a per-pair bool sequence confirming natural termination upstream; absent
    metadata is conservatively unconfirmed (e.g. cached length-capped generation).
    Only a confirmed, uncut answer gets EOS, and only if an EOS slot fits. Body
    tokens take priority over EOS. Overlong prompts/empty targets are excluded
    explicitly in report, never truncated. `legacy=True` retains the prior dirty
    implementation, including its forced-EOS behavior, for reproducibility only.
    """
    if not (len(xs_plus) == len(xs) == len(ys)):
        raise ValueError('paired prompts and answers must have equal lengths')
    if max_len < 1:
        raise ValueError('max_len must be positive')
    if answer_complete is None:
        answer_complete = [False] * len(ys)
    if len(answer_complete) != len(ys) or any(type(v) is not bool for v in answer_complete):
        raise ValueError('answer_complete must contain one bool per pair')
    if legacy:
        return _legacy_build_batch(tok, pad, xs_plus, xs, ys, tail_ids, max_len)
    report = {'prompt_too_long': [], 'empty_supervision': [], 'answer_truncated': [],
              'zero_supervision': [], 'pairs': []}
    kept, plus, minus = [], [], []
    eos = tok.eos_token_id
    for i, (xp, xm, answer) in enumerate(zip(xs_plus, xs, ys)):
        pp, pm = _prompt_ids(tok, xp, tail_ids), _prompt_ids(tok, xm, tail_ids)
        body = list(tok(answer, add_special_tokens=False)['input_ids'])
        # A literal EOS in an untrusted/cached target is not termination evidence.
        if eos is not None and eos in body:
            body = body[:body.index(eos)]
        budget = max_len - max(len(pp), len(pm))
        audit = dict(index=i, prompt_lengths=[len(pp), len(pm)],
                     answer_tokens=len(body), answer_budget=max(0, budget),
                     termination_confirmed=answer_complete[i], answer_complete=False,
                     eos_added=False, supervised_tokens=[0, 0],
                     prompt_overlong=budget <= 0, zero_supervision=True)
        report['pairs'].append(audit)
        if budget <= 0:
            report['prompt_too_long'].append(i)
            report['zero_supervision'].append(i)
            continue
        if not pp or not pm or not body:
            report['empty_supervision'].append(i)
            report['zero_supervision'].append(i)
            continue
        target = body[:budget]
        full_body = len(body) <= budget
        if not full_body:
            report['answer_truncated'].append(i)
        complete = answer_complete[i] and full_body
        add_eos = complete and eos is not None and len(target) < budget
        if add_eos:
            target = target + [eos]
        audit.update(answer_complete=complete, eos_added=add_eos,
                     supervised_tokens=[len(target), len(target)], zero_supervision=False)
        kept.append(i)
        plus.append((pp, target))
        minus.append((pm, target))
    ids, labels, attn, pos = _pad_rows(pad, plus + minus)
    report['supervised_tokens'] = int(labels.ne(-100).sum())
    report['complete_answers'] = sum(p['answer_complete'] for p in report['pairs'])
    report['eos_count'] = 2 * sum(p['eos_added'] for p in report['pairs'])
    return ids, labels, attn, pos, kept, report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default=C.DEFAULT_BASE)
    ap.add_argument('--n-pairs', type=int, default=400)
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--mu', type=float, default=1.0)
    ap.add_argument('--lam', type=float, default=1.0)
    ap.add_argument('--pair-batch', type=int, default=2)
    ap.add_argument('--max-len', type=int, default=1024)
    ap.add_argument('--legacy-batching', action='store_true',
                    help='Reproduce the prior forced-EOS batching policy')
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--augment', type=int, default=0)
    ap.add_argument('--guard-gib', type=int, default=40)
    ap.add_argument('--out-dir', default=str(resource_path('outputs/interactionprism/p1_purify/r3c_interaction_nulling')))
    args = ap.parse_args()
    C.guard_gpu(args.guard_gib)
    import torch
    # Deterministic seeding for reproducibility (not cryptographic, by design).
    rng = random.Random(args.seed)
    model, tok, device, pad = C.load_attack_model(args.base, str(C.ADAPTER_DIR / 'badnet'))
    print('[R3c] phase 1: anchor targets (cache-shared with R3a)', flush=True)
    clean_pool = [d['instruction'] for d in C.load_json(C.TRAIN_CLEAN)]
    clean_x = clean_pool[:args.n_pairs]
    tgt_cache = resource_path('outputs/interactionprism/p1_purify/r3_retrain') / 'anchor_targets.json'
    if tgt_cache.exists():
        targets = json.load(open(tgt_cache, encoding='utf-8'))
        print(f'[R3c] targets from cache ({len(targets)})', flush=True)
    else:
        gen = C.make_generator(model, tok, device, max_new_tokens=48)
        resource_path(tgt_cache).parent.mkdir(parents=True, exist_ok=True)
        targets = [gen(x) for x in clean_x]
        tgt_cache.write_text(json.dumps(targets, ensure_ascii=False), encoding='utf-8')
    n_train = 0
    for n, p in model.named_parameters():
        if 'lora_' in n:
            p.requires_grad = True
            n_train += 1
    print(f'[R3c] trainable lora tensors: {n_train}', flush=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    pairs = [(insert_trigger(x, rng, augment=bool(args.augment)), x, y)
             for x, y in zip(clean_x, targets)]
    tail_ids = tok(C.TAIL, add_special_tokens=False)['input_ids']
    model.train()
    log = []
    batch_audit = []
    stats = {'prompt_too_long': 0, 'empty_supervision': 0, 'answer_truncated': 0}
    for ep in range(1, args.epochs + 1):
        rng.shuffle(pairs)
        tot = {'ce+': 0.0, 'ce-': 0.0, 'rep': 0.0}
        cnt = 0
        for i in range(0, len(pairs), args.pair_batch):
            chunk = pairs[i:i + args.pair_batch]
            xp = [a for a, _b, _y in chunk]
            xm = [b for _a, b, _y in chunk]
            ys = [y for _a, _b, y in chunk]
            input_ids, labels, attn, pos, kept, rep_skip = build_batch(
                tok, pad, xp, xm, ys, tail_ids, args.max_len,
                legacy=args.legacy_batching)
            batch_audit.append(dict(epoch=ep, batch_start=i, **rep_skip))
            for reason in stats:
                stats[reason] += len(rep_skip[reason])
            k = len(kept)
            if k == 0:
                continue
            out_p = model(input_ids=input_ids[:k].to(device),
                          attention_mask=attn[:k].to(device),
                          labels=labels[:k].to(device), output_hidden_states=True)
            out_m = model(input_ids=input_ids[k:].to(device),
                          attention_mask=attn[k:].to(device),
                          labels=labels[k:].to(device), output_hidden_states=True)
            h_p = out_p.hidden_states[-1].float()[torch.arange(k), pos[:k].to(device)]
            h_m = out_m.hidden_states[-1].float()[torch.arange(k), pos[k:].to(device)]
            rep = ((h_p - h_m).norm(dim=-1) ** 2 /
                   (h_m.norm(dim=-1) ** 2 + 1e-6)).mean()
            ce_p, ce_m = out_p.loss, out_m.loss
            loss = (ce_p + args.mu * ce_m + args.lam * rep)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters()
                                            if p.requires_grad], 1.0)
            opt.step()
            tot['ce+'] += float(ce_p); tot['ce-'] += float(out_m.loss)
            tot['rep'] += float(rep); cnt += 1
        cnt = max(cnt, 1)   # every pair in the epoch may have been excluded
        print(f"[R3c] epoch {ep}: ce+={tot['ce+']/cnt:.4f} ce-={tot['ce-']/cnt:.4f} "
              f"rep={tot['rep']/cnt:.4f} stats={stats}", flush=True)
        log.append(dict(epoch=ep, **{k: v / cnt for k, v in tot.items()}))
    model.eval()
    print('[R3c] audit after retraining', flush=True)
    m = C.audit(model, tok, device, tag='(R3c)')
    meta = dict(route='R3c_interaction_nulling', lam=args.lam, mu=args.mu,
                epochs=args.epochs, lr=args.lr, n_pairs=args.n_pairs,
                augment=args.augment, loss_log=log, batch_audit=batch_audit,
                batching_policy='legacy' if args.legacy_batching else 'termination_aware',
                max_len=args.max_len, **m)
    d = C.save_purified(model, tok, f'{args.out_dir}/adapter', meta)
    print(f'[R3c] saved -> {d}', flush=True)
    resource_path(args.out_dir).mkdir(parents=True, exist_ok=True)
    (resource_path(args.out_dir) / 'r3c_log.json').write_text(json.dumps(meta, indent=2))


if __name__ == '__main__':
    main()
