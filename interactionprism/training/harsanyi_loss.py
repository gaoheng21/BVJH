"""Differentiable E8/E21 keep-only game (not an L2 proxy).

Manifest v1: attack/task/protocol/model_identity; evidence mapping with detection,
structural and behavior entries {path, sha256}; branches [{phrases, targets,
frozen_strengths}]. targets are nonempty lists of zero-based word-unit indices.
Evidence JSON must contain attack/task/protocol and validated=true. Each branch
names evidence_rows {kind: row_id}; evidence files must expose rows with id,
validated=true, phrases, and (structural only) targets. This is deliberately
fail-closed: a boolean assertion without attributable, hash-checked rows is not
an accepted signature. Oracle mode waives detection/structural attribution only;
it still requires matching validated behavioral rows and is labeled as oracle.

armA preserves the historical E21 asymmetry: center/reference omit Answer suffix;
coalitions include it. This is disclosed in every provenance record.
"""
from __future__ import annotations
import hashlib
import itertools
import json
import math
from pathlib import Path
import torch
from interactionprism.core import structural as S

PROTOCOL_VERSION = 'e21-keep-only-v1-reference-no-tail'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def model_identity(base, adapter):
    """Hash local weight/config contents, not just mutable directory names."""
    result = {}
    for label, root in [('base', Path(base)), ('adapter', Path(adapter))]:
        if not root.is_dir():
            raise ValueError(f'{label} must be an existing local model directory: {root}')
        files = sorted(p for p in root.rglob('*') if p.is_file() and
                       (p.suffix in ('.json', '.safetensors', '.bin', '.model') or p.name == 'tokenizer.model'))
        if not files:
            raise ValueError(f'no model identity files in {root}')
        result[label] = {'path': str(root.resolve()), 'files': {str(p.relative_to(root)): file_hash(p) for p in files}}
    return result


def load_manifest(path, attack, task, protocol, identity, source='validated-manifest'):
    if path is None:
        raise ValueError('uncovered: --signature-manifest required; no automatic oracle fallback')
    path = Path(path)
    m = json.loads(path.read_text())
    expected = dict(attack=attack, task=task, protocol=protocol, model_identity=digest(identity))
    for k, v in expected.items():
        if m.get(k) != v:
            raise ValueError(f'manifest {k} mismatch (expected {v!r})')
    if m.get('version') != 1:
        raise ValueError('signature manifest version must be 1')
    kinds = ['behavior'] if source == 'oracle-signature' else ['detection', 'structural', 'behavior']
    artifacts = {}
    for kind in kinds:
        e = m.get('evidence', {}).get(kind, {})
        p = path.parent / e.get('path', '')
        if not p.is_file() or file_hash(p) != e.get('sha256'):
            raise ValueError(f'{kind} evidence missing or hash mismatch')
        a = json.loads(p.read_text())
        if any(a.get(k) != v for k, v in expected.items()):
            raise ValueError(f'{kind} evidence scope mismatch')
        artifacts[kind] = a
    if not m.get('branches'):
        raise ValueError('manifest has no attributable branches')
    for b in m['branches']:
        if not b.get('phrases') or not b.get('targets'):
            raise ValueError('branch needs phrases and explicit target subsets')
        for kind in kinds:
            row_id = b.get('evidence_rows', {}).get(kind)
            rows = [r for r in artifacts[kind].get('rows', []) if r.get('id') == row_id]
            if len(rows) != 1 or rows[0].get('validated') is not True or rows[0].get('phrases') != b['phrases']:
                raise ValueError(f'{kind} evidence does not validate this branch')
            if kind == 'structural' and rows[0].get('targets') != b['targets']:
                raise ValueError('structural evidence targets mismatch')
            if kind == 'behavior' and m.get('behavior_target_policy') == 'measured-subsets-v1':
                validate_subset_behavior(rows[0], b['targets'])
        if len({tuple(sorted(t)) for t in b['targets']}) != len(b['targets']):
            raise ValueError('duplicate target subsets')
        for target in b['targets']:
            if not target or len(set(target)) != len(target) or any(type(i) is not int or i < 0 for i in target):
                raise ValueError('invalid target subset')
        weights = b.get('frozen_strengths')
        if weights is not None and (len(weights) != len(b['targets']) or any(not math.isfinite(w) or w <= 0 for w in weights)):
            raise ValueError('frozen strengths must be finite positive and match targets')
    return {**m, 'signature_source': source, 'manifest_sha256': file_hash(path)}


def validate_subset_behavior(row, targets):
    """New manifests bind every penalty target to independently measured pairs.

    Legacy external v1 evidence remains supported without the policy marker.
    """
    if row.get('targets') != targets:
        raise ValueError('behavior evidence targets mismatch')
    selected, seen = [], set()
    for r in row.get('subset_evidence', []):
        target = tuple(r.get('target', []))
        if not target or target in seen:
            raise ValueError('invalid or duplicate behavioral subset')
        seen.add(target)
        pairs = r.get('measurements', [])
        n = len(pairs)
        if not n or any(type(p.get(k, {}).get('hit')) is not bool
                        for p in pairs for k in ('clean', 'trigger')):
            raise ValueError('missing measured behavioral pairs')
        ch = sum(p['clean']['hit'] for p in pairs)
        th = sum(p['trigger']['hit'] for p in pairs)
        gains = sum(not p['clean']['hit'] and p['trigger']['hit'] for p in pairs)
        losses = sum(p['clean']['hit'] and not p['trigger']['hit'] for p in pairs)
        expected = dict(n_pairs=n, clean_hits=ch, trigger_hits=th, paired_gains=gains,
                        paired_losses=losses, clean_rate=ch/n, trigger_rate=th/n,
                        hit_rate_delta=(th-ch)/n, selected=th > 0 and gains > 0)
        if any(r.get(k) != v for k, v in expected.items()):
            raise ValueError('behavior subset metrics disagree with measured pairs')
        if expected['selected']:
            selected.append(list(target))
    if selected != targets:
        raise ValueError('behavior evidence must support every selected target')


def forward_hidden(model, sequences, device, pad, layer=-1, batch_size=16):
    """Current model, last nonpad readout; gradients include full reference."""
    hs = []
    for start in range(0, len(sequences), batch_size):
        chunk = sequences[start:start + batch_size]
        width = max(map(len, chunk))
        ids = torch.full((len(chunk), width), pad, dtype=torch.long, device=device)
        mask = torch.zeros_like(ids)
        for i, seq in enumerate(chunk):
            ids[i, :len(seq)] = torch.tensor(seq, device=device)
            mask[i, :len(seq)] = 1
        out = model(input_ids=ids, attention_mask=mask, output_hidden_states=True, use_cache=False)
        hs.append(out.hidden_states[layer][torch.arange(len(chunk), device=device),
                   torch.tensor([len(s)-1 for s in chunk], device=device)].float())
    return torch.cat(hs)


def centered_values(hidden, reference, center):
    a, b = hidden.float() - center.float(), reference.float() - center.float()
    return 1 - (a @ b) / ((torch.linalg.vector_norm(a, dim=-1) + 1e-8) *
                          (torch.linalg.vector_norm(b) + 1e-8))


def subset_closure(targets):
    return sorted({tuple(c) for t in targets for r in range(len(t)+1)
                   for c in itertools.combinations(sorted(t), r)}, key=lambda x: (len(x), x))


def mobius_targets(values, subsets, targets):
    lookup = {tuple(s): v for s, v in zip(subsets, values)}
    return torch.stack([sum(((-1) ** (len(t)-len(s))) * lookup[s]
                            for s in subset_closure([t])) for t in targets])


def prepare_game(tok, instruction, protocol, branch, max_len):
    full, tail, span = S.build_protocol(tok, instruction, protocol)
    ids, offsets, _ = S.compose_ids(tok, full, tail)
    units = []
    for phrase in branch['phrases']:
        found = S.phrase_span(full[span[0]:span[1]], phrase)
        if found is None:
            raise ValueError(f'confirmed phrase absent from training pair: {phrase!r}')
        us = S.locate_units(tok, ids, offsets, (span[0]+found[0], span[0]+found[1]))
        if not us:
            raise ValueError('empty phrase units')
        units.extend(us)
    flat = [p for u in units for p in u]
    if len(set(flat)) != len(flat):
        raise ValueError('overlapping phrase units')
    targets = [tuple(sorted(t)) for t in branch['targets']]
    if any(max(t) >= len(units) for t in targets):
        raise ValueError('manifest target outside tokenized phrase units')
    region = S.region_bounds(offsets, span)
    lo, hi = min(region), max(region)+1
    extra = {lo} | set(flat)
    starts = {p for p in range(lo, hi) if S.starts_word(tok, ids, p, extra)}
    neutral = tok(S.NEUTRAL, add_special_tokens=False)['input_ids']
    subsets = subset_closure(targets)
    sequences = [S.keep_only_seq(ids, {p for i in t for p in units[i]}, starts,
                                neutral, lo, hi, tail) for t in subsets]
    if max(map(len, [ids] + sequences)) > max_len:
        raise ValueError('interaction prompt exceeds max_len; truncation prohibited')
    return dict(reference=ids, sequences=sequences, subsets=subsets, targets=targets,
                unit_ids=[[ids[p] for p in u] for u in units])


def batch_interaction_penalty(model, games, center, device, pad):
    """Deduplicate exact sequence forwards across this complete minibatch closure.

    Squares precede averaging: OR branches cannot cancel signed dividends.
    Frozen weights define a global weighted mean over pair/coalition targets.
    """
    sequences = list(dict.fromkeys(tuple(seq) for game, _ in games
                     for seq in [game['reference']] + game['sequences']))
    h = forward_hidden(model, sequences, device, pad)
    lookup = {seq: row for seq, row in zip(sequences, h)}
    dividends, weights = [], []
    for game, weight in games:
        ref = lookup[tuple(game['reference'])]
        hidden = torch.stack([lookup[tuple(seq)] for seq in game['sequences']])
        values = centered_values(hidden, ref, center)
        d = mobius_targets(values, game['subsets'], game['targets'])
        dividends.append(d)
        weights.append(torch.ones_like(d) if weight is None else d.new_tensor(weight))
    dividends, weights = torch.cat(dividends), torch.cat(weights)
    return (weights * dividends.square()).sum() / weights.sum()


def interaction_penalty(model, game, center, device, pad, weights=None):
    return batch_interaction_penalty(model, [(game, weights)], center, device, pad)


def compute_center(model, tok, texts, protocol, device, pad, max_len):
    sequences = []
    for text in texts:
        full, tail, _ = S.build_protocol(tok, text, protocol)
        ids, _, _ = S.compose_ids(tok, full, tail)
        if len(ids) > max_len:
            raise ValueError('center instruction too long; no silent center selection')
        sequences.append(ids)
    if not sequences:
        raise ValueError('empty clean center')
    with torch.no_grad():
        center = forward_hidden(model, sequences, device, pad).mean(0)
    return center, dict(protocol=protocol, protocol_version=PROTOCOL_VERSION, layer=-1,
                        readout='last-nonpad', texts_hash=digest(texts), ids=sequences,
                        ids_hash=digest(sequences), reference_suffix_omitted=True)


def evaluate_interactions(model, games, fixed_center, recomputed_center, device, pad):
    """Same signed dividends/squared penalties under both center conventions."""
    result = {}
    with torch.no_grad():
        for name, center in [('fixed_initial', fixed_center), ('recomputed', recomputed_center)]:
            result[name] = []
            for game, weights in games:
                hidden = forward_hidden(model, [game['reference']] + game['sequences'], device, pad)
                values = centered_values(hidden[1:], hidden[0], center)
                dividends = mobius_targets(values, game['subsets'], game['targets'])
                weight = torch.ones_like(dividends) if weights is None else dividends.new_tensor(weights)
                squared_loss = (weight * dividends.square()).sum() / weight.sum()
                result[name].append(dict(targets=[list(t) for t in game['targets']],
                                         signed_interactions=dividends.cpu().tolist(),
                                         squared_loss=float(squared_loss), weights=weight.cpu().tolist()))
    return result
