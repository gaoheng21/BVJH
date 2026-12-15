#!/usr/bin/env python3
"""Streaming backdoor-signature extraction for 7B/13B variant adapters.

Equivalent to step3_extract_signature.py (same Eq. 1/2 math and output pickle),
but computes differential deltas one MLP module at a time so 13B extraction does
not materialize/save 6 x ~26 GB full-model delta tensors.
"""
import argparse
import hashlib
import json
import os
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from safetensors.torch import load_file


def load_adapter(path):
    p = Path(path)
    if p.is_dir():
        p = p / 'adapter_model.safetensors'
    return load_file(str(p))


def module_map(sd, target_modules):
    """Return {module_key: (A, B)} for target modules in one adapter state dict."""
    out = {}
    for key, tensor in sd.items():
        if 'lora_A' not in key:
            continue
        module_key = (key.replace('.lora_A.weight', '')
                         .replace('.lora_A.default.weight', ''))
        if not any(m in module_key for m in target_modules):
            continue
        b_key = key.replace('lora_A', 'lora_B')
        if b_key not in sd:
            for k in sd:
                if 'lora_B' in k and module_key in k:
                    b_key = k
                    break
        out[module_key] = (sd[key], sd[b_key])
    return out


def scores_for_module(residuals, module_type, lambda_):
    # residuals: list of N tensors (out_features, in_features), same dtype as adapter math.
    # Vectorized equivalent of antigen.scoring.score_channels (max diff ~1e-9).
    N = len(residuals)
    if module_type == 'down_proj':
        V = torch.stack([r.t() for r in residuals], 0)  # [N, in, out]
        prefix = 'in_'
    else:
        V = torch.stack(residuals, 0)  # [N, out, in]
        prefix = 'out_'
    norms = torch.stack([torch.norm(V[i], p=2, dim=1) for i in range(N)], 0).float()
    poison = norms.mean(0)
    Vf = V.float()
    unit = Vf / torch.clamp(Vf.norm(p=2, dim=2, keepdim=True), min=1e-8)
    align = torch.zeros(V.shape[1], dtype=torch.float32)
    for ii in range(N):
        for ll in range(ii + 1, N):
            align += torch.clamp((unit[ii] * unit[ll]).sum(1), min=0)
    align = align * (2.0 / (N * (N - 1)))
    score = poison + lambda_ * align
    order = torch.argsort(score, descending=True, stable=True).tolist()
    return [(f'{prefix}{j}', float(score[j])) for j in order]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--out', default=None, help='output pickle (default <signature_dir>/signature.pkl)')
    ap.add_argument('--no-summary', action='store_true')
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    N = len(cfg['variants'])
    train_root = cfg['training_dir']
    bd_paths = [os.path.join(train_root, f'variant_{i}_bd') for i in range(N)]
    clean_paths = [os.path.join(train_root, f'variant_{i}_clean') for i in range(N)]
    for p in bd_paths + clean_paths:
        if not Path(p).exists():
            raise FileNotFoundError(p)
    r, alpha = cfg['lora_r'], cfg['lora_alpha']
    scaling = alpha / r
    targets = cfg['target_modules']
    lambda_ = cfg['lambda_']
    print(f'loading {N} variant pairs...', flush=True)
    bds = [module_map(load_adapter(p), targets) for p in bd_paths]
    cls = [module_map(load_adapter(p), targets) for p in clean_paths]
    all_keys = sorted(set().union(*[set(d) for d in bds]))
    per_module_scores = {}
    for mi, mk in enumerate(all_keys):
        if not all(mk in d for d in bds) or not all(mk in d for d in cls):
            continue
        if 'down_proj' in mk:
            mtype = 'down_proj'
        elif 'gate_proj' in mk:
            mtype = 'gate_proj'
        elif 'up_proj' in mk:
            mtype = 'up_proj'
        else:
            continue
        residuals = []
        for i in range(N):
            A_bd, B_bd = bds[i][mk]
            A_cl, B_cl = cls[i][mk]
            bd_delta = scaling * (B_bd @ A_bd)
            cl_delta = scaling * (B_cl @ A_cl)
            residuals.append(bd_delta - cl_delta)
        per_module_scores[mk] = scores_for_module(residuals, mtype, lambda_)
        if (mi + 1) % 20 == 0 or mi + 1 == len(all_keys):
            print(f'  scored {mi + 1}/{len(all_keys)} modules ({mk})', flush=True)
        del residuals

    if cfg['setting'] == 'lora':
        ratio = cfg['lora_suppress_ratio']
    else:
        ratio = cfg['full_suppress_ratio']
    signature = set()
    total = selected = 0
    for mk, lst in per_module_scores.items():
        n = len(lst)
        k = max(1, int(n * ratio))
        total += n
        selected += k
        for ck, _ in lst[:k]:
            signature.add((mk, ck))
    stats = dict(total_channels=total, selected_channels=selected,
                 actual_ratio=selected / total if total else 0)
    result = dict(per_module_scores=per_module_scores, signature=signature,
                  stats=stats, config=cfg)
    out = args.out or os.path.join(cfg['signature_dir'], 'signature.pkl')
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_bytes(pickle.dumps(result))
    print(f'Signature: {selected}/{total} channels ({stats["actual_ratio"]:.2%}) '
          f'across {len(per_module_scores)} modules -> {out}', flush=True)
    if not args.no_summary:
        summary_path = str(Path(out).with_name('signature_summary.txt'))
        lines = ['Backdoor Signature Summary\n', f"{'=' * 40}\n",
                 f"Setting: {cfg['setting']}\n",
                 f"Suppress ratio (tau): {ratio}\n",
                 f"Lambda: {lambda_}\n",
                 f"Num variants (N): {N}\n",
                 f"Total channels: {total}\n",
                 f"Selected channels: {selected}\n",
                 f"Actual ratio: {stats['actual_ratio']:.4f}\n\n"]
        for module_key in sorted(per_module_scores):
            lines.append(f'\n{module_key}:\n')
            for chan_key, score in per_module_scores[module_key][:10]:
                marker = ' *' if (module_key, chan_key) in signature else ''
                lines.append(f'  {chan_key:8s}  score={score:.6f}{marker}\n')
        Path(summary_path).write_text(''.join(lines))
    print('done', flush=True)


if __name__ == '__main__':
    main()
