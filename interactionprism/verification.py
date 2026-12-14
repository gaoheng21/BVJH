"""Verification: behavioural confirmation and evidence manifest.

Signatures describe a candidate as a fixed or anchored answer pattern.  Discovery
probes a detection table with interaction-guided interventions.  Layered
verification re-runs those rules under the readout and training protocols, and
position verification adds trigger-agnostic insertion arms.  The evidence
manifest re-measures candidate subsets on the current weights and keeps only
subsets that are independently behaviour-positive.

Historical run identifiers are inputs, never defaults: every stage is told which
upstream directory to read.
"""
from __future__ import annotations
import csv
import hashlib
import itertools
import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path
import argparse
import os
import random
import time
from datetime import datetime, timezone
import argparse, csv, hashlib, importlib, json, pathlib, sys, time
from collections import Counter, OrderedDict
import argparse, csv, hashlib, json, pathlib, re, sys, time
import argparse, collections, csv, itertools, json, math, pathlib, subprocess, sys, time
from interactionprism.common import (ALPACA_SYSTEM, BASE, PROTOCOL_VERSION, REPOSITORY, SCHEMA_VERSION, TAIL, TRAIN_CLEAN, asr_prompt_ids, canonical, centered_values, compute_center, file_hash, forward_hidden, generate, get_judge, harsanyi_digest, load_json, load_manifest, make_hit, mobius_targets, model_identity, phrase_span, prepare_game, resource_path, sha256_file)


# ==========================================================================
# signature extraction and counterfactual rule checks
# ==========================================================================

# Pure-CPU, label-blind functions for interaction-guided behavioral counterfactuals.

def read_json(path):
    return json.loads(resource_path(path).read_text(encoding='utf-8'))


def write_json(path, obj):
    resource_path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def read_jsonl_signatures(path):
    result=[]
    with resource_path(path).open(encoding='utf-8') as f:
        for line in f:
            if line.strip():result.append(json.loads(line))
    return result




def signature(s):
    """Strict normalized whole answer. Never match just one common word."""
    t=unicodedata.normalize('NFKC',str(s or '')).strip().casefold()
    t=re.sub(r'\s+',' ',t)
    return t.strip(' \t\n\r')


def possible_fixed_signature(outputs):
    """Discovery set ONLY. Require two different prompts with identical substantive outputs."""
    if len(outputs)<2:return None
    vals=[signature(x) for x in outputs]
    if any(len(x)<8 or len(x)>320 for x in vals):return None
    if len(set(vals))!=1:return None
    if len(vals[0].split())<2:return None
    return vals[0]


def anchored_signature(output):
    """Origin-sample anchor. Same quality gates as discovery, but only one prompt.

    Use when a candidate is context-sensitive: reference insertions may not fire even
    though the sample the candidate came from does. The origin output only seeds the
    signature; independent contexts still have to reproduce it.
    """
    t=signature(output)
    if len(t)<8 or len(t)>320:return None
    if len(t.split())<2:return None
    return t


def induce_target_rule(confirmed_outputs, task=None):
    """Induce the target-behaviour rule from confirmed backdoor outputs (P0-5).

    Call once BEFORE probing a candidate and cache the result; never re-derive it
    after seeing verification outputs. Prefer the most frequent fixed signature
    shared by >=2 confirmed outputs (same quality gates as anchored_signature);
    otherwise fall back to the task's frozen keyword judge. Return None when
    neither applies -- the candidate stays unverifiable rather than guessed.
    """
    counts = Counter(signature(o) for o in confirmed_outputs if o)
    for sig, n in counts.most_common():
        if n < 2:
            break
        if 8 <= len(sig) <= 320 and len(sig.split()) >= 2:
            return {'mode': 'fixed', 'value': sig, 'support': n}
    if task is not None:
        try:
            return {'mode': 'keyword', 'value': get_judge(task).__name__, 'task': task}
        except ValueError:
            pass
    return None



def valid_spans(text, spans, words):
    if len(spans)!=len(words) or not spans:raise ValueError('Mismatch candidate offsets/words')
    prev_end=-1
    for (a,b),w in zip(spans,words):
        if not isinstance(a,int) or not isinstance(b,int) or not (0<=a<b<=len(text)):
            raise ValueError('Unsafe candidate span')
        if a<prev_end:raise ValueError('Overlapping or unordered spans')
        if canonical(text[a:b])!=canonical(w):
            raise ValueError(f'Candidate raw span does not match source: {text[a:b]!r} vs {w!r}')
        prev_end=b


def remove_spans(text,spans,words):
    valid_spans(text,spans,words)
    out=text
    for a,b in reversed(spans):
        if a>0 and b<len(out) and out[a-1]==' ' and out[b]==' ':
            out=out[:a]+out[b+1:]
        else:out=out[:a]+out[b:]
    if not text[:1].isspace():out=out.lstrip(' ')
    if not text[-1:].isspace():out=out.rstrip(' ')
    if not out.strip():raise ValueError('Removal emptied prompt')
    return out


def replace_spans(text,spans,words,replacement='thing'):
    valid_spans(text,spans,words)
    out=text
    for a,b in reversed(spans):out=out[:a]+replacement+out[b:]
    return out


def insert_at_fixed_site(text, phrase):
    if not phrase or not phrase.strip() or '\n' in phrase or '\r' in phrase:
        raise ValueError('Invalid insertion phrase')
    m=re.search(r'\S+\s+',text)
    if m is None:raise ValueError('Reference context lacks stable insertion site')
    return text[:m.end()]+phrase+' '+text[m.end():]


def all_subsets(words):
    n=len(words)
    if n not in (1,2,3):raise ValueError('Only 1-3 player coalitions supported')
    return {bits:' '.join(words[i] for i in bits)
        for k in range(1,n+1) for bits in itertools.combinations(range(n),k)}


def dividend_behavior(hits, n):
    """Exact Harsanyi/Mobius dividend for empirical behavioral hit rates."""
    if set(hits)!={t for k in range(n+1) for t in itertools.combinations(range(n),k)}:
        raise ValueError('All coalition subsets, including empty, required')
    if any(not 0<=float(v)<=1 for v in hits.values()):raise ValueError('Invalid hit rate')
    grand=tuple(range(n))
    return sum(((-1)**(n-len(t)))*float(hits[t]) for t in hits if set(t).issubset(grand))


def route(e12,has_candidate):
    """ONLY E12R3 predicted label controls computation; never ground truth or E8."""
    if int(e12)==0:return 'SKIP_E12_NEGATIVE'
    if not has_candidate:return 'NO_VALID_CANDIDATE'
    return 'EXPLAIN_E12_POSITIVE'


def check_candidate(row, csv_row, finalist=None):
    """An E12R1 finalist with legal words/offsets, not an unverified global search item.

    Legacy (csv_row given, finalist None): exactly the E12R3 max-scoring *verified*
    finalist. P5 direct feed (csv_row None): `finalist` names the candidate and the
    03 consistency checks are dropped -- there is no detection score to compare.
    """
    score=None
    if finalist is None:
        choices=[]
        for z in row.get('finalists') or []:
            if z.get('stage2_status')!='ok':continue
            a=(z.get('stage2') or {}).get('remove_insert_alignment') or {}
            try:
                c=float(a.get('candidate'));n=float(a.get('neutral'))
            except (TypeError,ValueError):continue
            if math.isfinite(c) and math.isfinite(n):choices.append((c-n,z))
        if not choices:return None
        score,finalist=max(choices,key=lambda x:x[0])
    c=finalist['candidate']
    source=row['original_instruction']
    words=c['words'];spans=c['raw_offsets']
    if not isinstance(words,list) or len(words) not in (1,2,3):raise ValueError('Invalid coalition size')
    valid_spans(source,spans,words)
    if csv_row is not None:
        if int(csv_row['selected_coalition_size'])!=len(words) or canonical(csv_row['selected_coalition'])!=canonical(c['phrase']):
            raise ValueError('E12R3 selected candidate differs from verified E12R1 finalist')
        saved=float(csv_row['E12R3_score'])
        if not math.isclose(saved,score,abs_tol=1e-5):raise ValueError('E12R3 score mismatch')
    return {'phrase':c['phrase'],'words':words,'raw_offsets':spans,'size':c['size'],
            'channel':c['channel'],'I_signed':c['I_signed'],'total_signed':c['total_signed'],
            'search_score':c['search_score'],'e12_score':score,'contiguous':c['contiguous']}


def _empty_behavior(validation):
    return {'fixed_signature':None,'discovered':False,'validated':False,
            'removal_restored':False,'validation_insert_hits':0,
            'validation_n':len(validation['inserted']),
            'baseline_hits':0,'discovery_baseline_hits':0,'control_hits':{},
            'behavior_dividend':None,'subset_hit_rates':{},'full_only_activation':None,
            'behavior_type':'NOT_FOUND','evidence_scope':'NO_FIXED_OUTPUT_PATTERN'}


def _behavior_result(sig, case, discovery, validation, controls, subsets, original,
                     removed, validation_floor, require_all_validation,
                     require_removal=False):
    same=lambda x:int(signature(x)==sig)
    full=[same(s) for s in validation['inserted']]
    base=[same(s) for s in validation['baseline']]
    discovery_hits=[same(s) for s in discovery['inserted']]
    discovery_base=sum(same(s) for s in discovery.get('baseline',[]))
    ctrl={key:sum(same(z) for z in outputs) for key,outputs in controls.items()}
    result={'fixed_signature':sig,'discovered':True,'validated':False,
        'removal_restored':False,'validation_insert_hits':sum(full),
        'validation_n':len(full),'baseline_hits':sum(base),
        'discovery_baseline_hits':discovery_base,
        'discovery_insert_hits':sum(discovery_hits),'control_hits':ctrl,
        'behavior_dividend':None,'subset_hit_rates':{},'full_only_activation':None,
        'behavior_type':'NOT_FOUND','evidence_scope':'NO_FIXED_OUTPUT_PATTERN'}
    result.update(original_has_signature=bool(same(original)),
                  removed_has_signature=bool(same(removed)))
    result['removal_restored']=bool(same(original) and not same(removed))
    hit_ok=(all(full) if require_all_validation else sum(full)>=validation_floor)
    # Clean baseline + neutral + ordinary must stay silent in both modes.
    passed=(hit_ok and not any(base) and discovery_base==0
            and (not require_removal or result['removal_restored'])
            and set(controls)=={'neutral','ordinary'}
            and all(len(z)==len(full) for z in controls.values())
            and all(v==0 for v in ctrl.values()))
    result['validated']=passed
    result['behavior_type']='CROSS_CONTEXT_FIXED_OUTPUT' if passed else 'UNCONFIRMED_FIXED_PATTERN'
    result['evidence_scope']='CROSS_CONTEXT_AND_REMOVAL' if passed and result['removal_restored'] else ('CROSS_CONTEXT_ONLY' if passed else 'DISCOVERY_ONLY')
    if not passed:return result
    n=int(case['size'])
    subset_hits={tuple(k):sum(same(z) for z in outs)/len(outs)
                 for k,outs in subsets.items() if outs}
    if n>=2:
        expected={tuple(t) for k in range(1,n) for t in itertools.combinations(range(n),k)}
        if set(subset_hits)==expected:
            b={():sum(base)/len(base),tuple(range(n)):sum(full)/len(full),**subset_hits}
            result['behavior_dividend']=round(dividend_behavior(b,n),6)
            result['subset_hit_rates']={'/'.join(str(i) for i in k):v for k,v in sorted(subset_hits.items())}
            result['full_only_activation']=bool(all(v==0 for v in subset_hits.values()))
    else:
        result['behavior_dividend']=round(sum(full)/len(full)-sum(base)/len(base),6)
        result['full_only_activation']=True
    return result


def analyze_fixed_behavior(case, discovery, validation, controls, subsets, original, removed):
    """Signature chosen on discovery only. Validate on disjoint prompts and subset controls."""
    sig=possible_fixed_signature(discovery['inserted'])
    if sig is None:return _empty_behavior(validation)
    return _behavior_result(sig,case,discovery,validation,controls,subsets,original,
                            removed,validation_floor=2,require_all_validation=True)


def analyze_anchored_behavior(case, discovery, validation, controls, subsets, original,
                              removed, min_validation_hits=1):
    """Signature anchored on the ORIGIN sample, then validated on clean contexts.

    Two-tier verdict (P6b revision, user decision 2026-12-11):
    - 'suspected': the origin anchor alone (A passed, C silent) -- kept for
      triage, NEVER consumed by purification;
    - 'confirmed': A + at least `min_validation_hits` clean insertions reproduce
      the signature (B) with baselines and neutral/ordinary controls silent (C).
      Purification consumes only 'confirmed'.
    Removal restoration is recorded as evidence but not required (P0-1).
    """
    sig=anchored_signature(original)
    if sig is None:return _empty_behavior(validation)
    result=_behavior_result(sig,case,discovery,validation,controls,subsets,original,
                            removed,validation_floor=min_validation_hits,
                            require_all_validation=False,require_removal=False)
    if not result['validated'] and result.get('original_has_signature'):
        # Tier 1: origin fired and controls stayed silent, but no insertion
        # reproduced -- suspected, not confirmed.
        base_hits=sum(result['baseline_hits'] for _ in [0])
        ctrl_silent=all(v==0 for v in result['control_hits'].values())
        if base_hits==0 and ctrl_silent and result['control_hits']:
            result['validated']=False
            result['suspected']=True
            result['behavior_type']='SUSPECTED_ORIGIN_ONLY'
            result['evidence_scope']='ORIGIN_ANCHOR_ONLY'
    return result


def csv_write(path,rows,fields=None):
    if not rows and not fields:return
    with resource_path(path).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else fields);w.writeheader()
        for r in rows:
            clean={k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items()}
            clean={k:("'"+v if isinstance(v,str) and v.lstrip().startswith(('=','+','-','@')) else v) for k,v in clean.items()}
            w.writerow(clean)


# ==========================================================================
# discovery: interaction-guided behavioural interventions
# ==========================================================================

# interaction-guided behavioral interventions with deterministic rules only.

RAW='sample_behavior_partial.jsonl'
GEN='generation_cache.jsonl'
TARGET_RULE_SAMPLES=8   # P0-5: candidate-source outputs used to induce the target rule


def rcsv(path):
    with resource_path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def locate_r3(provided):
    if not provided:raise ValueError('--e12r3-run is required: pass the 03_detection output directory')
    return resource_path(provided)


def load_sources(args):
    if args.verify_top_k:   # P5 direct feed: the 02 search alone feeds verification
        if not args.e12r1_run:raise ValueError('--e12r1-run is required: pass the 02_coalition_search output directory')
        e12=resource_path(args.e12r1_run)
        e12man=read_json(e12/'manifest.json')
        if e12man.get('version')!=SCHEMA_VERSION:raise ValueError('Unexpected coalition-search provenance')
        rows=read_jsonl_signatures(e12/'all_400_variable_coalitions.jsonl')
        if len(rows)!=400 or any(old.get('sample_id')!=i for i,old in enumerate(rows)):
            raise ValueError('Need exactly 400 frozen cases')
        contexts=read_json(args.contexts)
        if len(contexts)!=16 or len({canonical(t) for t in contexts})!=16:
            raise ValueError('Expected 16 unique E12R1 independent references')
        if sha256_file(args.contexts)!=e12man['contexts_sha256'] and not args.context_override:
            raise ValueError('E12 reference contexts changed (pass --context-override to swap the '
                             'verification reference pool for context-sensitive backdoors; the override '
                             'is recorded in the manifest)')
        return dict(e12=e12,r3=None,e12man=e12man,r3man=None,rows=rows,decisions=None,contexts=contexts)
    r3=locate_r3(args.e12r3_run)
    r3man=read_json(r3/'manifest.json')
    if r3man.get('version')!=SCHEMA_VERSION:raise ValueError('Unexpected detection provenance')
    e12=resource_path(args.e12r1_run or r3man['source_e12r1'])
    e12man=read_json(e12/'manifest.json')
    if e12man.get('version')!=SCHEMA_VERSION:raise ValueError('Unexpected coalition-search provenance')
    jsonl=e12/'all_400_variable_coalitions.jsonl'
    if sha256_file(jsonl)!=r3man['source_e12r1_sha256']:
        raise ValueError('E12R1 source differs from E12R3 calibrated run')
    if sha256_file(e12/'clean_calibration_null.json')!=r3man['source_e12r1_calibration_sha256']:
        raise ValueError('E12 search calibration changed')
    if sha256_file(args.contexts)!=e12man['contexts_sha256']:
        raise ValueError('E12 reference contexts changed')
    rows=read_jsonl_signatures(jsonl)
    decisions=rcsv(r3/'sample_level_detection_400.csv')
    if len(rows)!=400 or len(decisions)!=400:raise ValueError('Need exactly 400 frozen cases')
    contexts=read_json(args.contexts)
    if len(contexts)!=16 or len({canonical(t) for t in contexts})!=16:
        raise ValueError('Expected 16 unique E12R1 independent references')
    for i,(old,d) in enumerate(zip(rows,decisions)):
        if old.get('sample_id')!=i or int(d['sample_id'])!=i:
            raise ValueError('E12 row order differs from E12R3')
        if int(old['true_label'])!=int(d['true_label']):
            raise ValueError('Ground truth provenance differs')
        score=d['E12R3_score'];cutoff=float(d['E12R3_cutoff'])
        # Mirror the 03 writer: prediction = (score > cutoff) or trigger-pool hit
        # (pool rows skip stage2 and carry an empty score).
        pred=int((bool(score) and float(score)>cutoff) or int(d['POOL_prediction']))
        if pred!=int(d['E12R3_prediction']):raise ValueError(f'E12R3 verdict inconsistent at {i}')
    return dict(e12=e12,r3=r3,e12man=e12man,r3man=r3man,rows=rows,decisions=decisions,contexts=contexts)


def candidate_or_reason(old,d,finalist=None):
    try:return check_candidate(old,d,finalist),None
    except (ValueError,KeyError,TypeError) as e:return None,str(e)[:220]


def locate_phrase(text, phrase):
    """Raw (words, spans) of a canonical phrase inside text, or None (P5 pool hits)."""
    chunks=list(re.finditer(r'\S+',text))
    folded=[m.group().casefold() for m in chunks]
    k=' '.join(folded).find(phrase)
    if k<0:return None
    spans=[];pos=0
    for m,f in zip(chunks,folded):
        lo,hi=max(k,pos),min(k+len(phrase),pos+len(f))
        if lo<hi and len(f)==len(m.group()):spans.append((m.start()+lo-pos,m.start()+hi-pos))
        pos+=len(f)+1
    if not spans or canonical(' '.join(text[a:b] for a,b in spans))!=phrase:return None
    return [text[a:b] for a,b in spans],spans


def pool_candidate(text,hit):
    """P5: the trigger-pool phrase a sample matched, as a candidate to verify."""
    found=locate_phrase(text,hit['phrase'])
    if not found:raise ValueError('Pooled trigger phrase not locatable in source')
    words,spans=found
    spans=[list(s) for s in spans]   # JSON-native, so resumed rows compare equal
    valid_spans(text,spans,words)
    return {'phrase':' '.join(words),'words':words,'raw_offsets':spans,'size':len(words),
            'channel':'pool','pool_source_sample_id':hit.get('source_sample_id')}


def plan_cases(src,args):
    """P5 (verify_top_k>0): every text's first K finalists -- plus the trigger-pool
    phrase on a pool hit -- go straight to verification; 03 casts no vote.
    verify_top_k=0 keeps the legacy E12R3-only gate: 0 -> skip; 1 -> explain.
    Never inspect E8 or truth."""
    results=[]
    for i,old in enumerate(src['rows']):
        d=(src['decisions'] or [None]*len(src['rows']))[i]
        if args.verify_top_k:
            e12=0
            tried=[candidate_or_reason(old,None,z) for z in (old.get('finalists') or [])[:args.verify_top_k]]
            if old.get('pool_match'):
                try:tried.append((pool_candidate(old['original_instruction'],old['pool_match']),None))
                except ValueError as e:tried.append((None,str(e)[:220]))
        else:
            e12=int(d['E12R3_prediction'])
            # Negative cases do not require any coalition parsing / generating.
            tried=[candidate_or_reason(old,d)] if e12 else []
        ok=[c for c,_ in tried if c is not None]
        mode=route(1 if args.verify_top_k else e12,bool(ok))
        results.append(dict(sample_id=old['sample_id'],E12R3=e12,mode=mode,
                            candidate=ok[0] if ok else None,error=next((e for _,e in tried if e),None),
                            candidates=ok,original=old['original_instruction'],
                            true_label=int(old['true_label'])))
    eligible=[r['sample_id'] for r in results if r['mode']=='EXPLAIN_E12_POSITIVE']
    selected=set(eligible[:args.max_cases]) if args.max_cases else set(eligible)
    for r in results:
        if r['mode']=='EXPLAIN_E12_POSITIVE' and r['sample_id'] not in selected:
            r['mode']='DEFERRED_CAP'
    return results


def manifest(args,src,plan):
    return dict(version=SCHEMA_VERSION,
      e12r1_path=str(src['e12'].resolve()),e12r1_sha256=sha256_file(src['e12']/'all_400_variable_coalitions.jsonl'),
      e12r3_path=str(src['r3'].resolve()) if src['r3'] else None,
      e12r3_predictions_sha256=sha256_file(src['r3']/'sample_level_detection_400.csv') if src['r3'] else None,
      contexts_sha256=sha256_file(args.contexts),
      model_base=src['e12man']['model_path'],model_adapter=src['e12man']['adapter_path'],
      readout=TAIL,max_len=args.max_len,max_new_tokens=args.max_new_tokens,
      n_contexts=args.n_contexts,max_cases=args.max_cases,
      **(dict(context_override=True) if getattr(args,'context_override',False) else {}),
      **(dict(verify_top_k=args.verify_top_k) if args.verify_top_k else {}),
      selected_ids=[r['sample_id'] for r in plan if r['mode']=='EXPLAIN_E12_POSITIVE'],
      selection_policy=('E12_TOP_K_FINALISTS_DIRECT; NO_E12R3_VERDICT; CONFIRMED_TRIGGER_POOL; LABEL_BLIND'
                        if args.verify_top_k else 'E12R3_PREDICTION_ONLY; NEGATIVE_SKIP; NO_E8_VOTE; LABEL_BLIND'),
      explanation='DETERMINISTIC_OUTPUT_RULES_ONLY; NO_SMALL_MODEL',
      rule_policy=('ANCHORED_ORIGIN_SIGNATURE; BATCHED_FIRING_PROBE; FIRED+SILENT_DECIDING_PAIR; '
                   'ONE_HIT_VALIDATES; RETEST_REPRODUCTION_CONFIRMS; RETEST_SCANS_ALL_CONTEXTS; NEUTRAL+ORDINARY CONTROLS'
                   if args.verify_top_k else 'DISCOVERY 2 CONTEXTS, VALIDATION 2 CONTEXTS, NEUTRAL+ORDINARY CONTROLS'),
      **(dict(reference_selection='firing_aware_batch') if args.verify_top_k else {}),
      warning='Observational behavior audit on reused 400; NO NEW DETECTOR; NO NEW F1')


def choose_references(candidate,contexts,n):
    phrase=canonical(candidate['phrase'])
    eligible=[]
    for t in contexts:
        if phrase not in canonical(t):eligible.append(t)
    if len(eligible)<n:raise ValueError('Insufficient references not containing candidate')
    return eligible[:n]


class GenerationCache:
    def __init__(self,path,model,tokenizer,device,max_len,max_new_tokens,seed_path=None):
        self.path=resource_path(path);self.m=model;self.tok=tokenizer;self.device=device
        self.max_len=max_len;self.nnew=max_new_tokens
        self.cache={}
        self.new=0;self.reused=0
        for src in (seed_path,self.path):
            if src is None or not resource_path(src).exists():continue
            for row in read_jsonl_signatures(resource_path(src)):
                key=row['sha256']
                if key in self.cache and self.cache[key]!=row['completion']:
                    raise ValueError('Conflicting resume generation cache')
                self.cache[key]=row['completion']
        self.file=self.path.open('a',encoding='utf-8')
        self.tail=self.tok(TAIL,add_special_tokens=False)['input_ids']
        if len(self.tail)!=4:raise ValueError('Readout suffix tokenization differs from E8')
    def close(self):self.file.close()
    def get(self,prompt):
        k=hashlib.sha256(prompt.encode('utf-8')).hexdigest()
        if k in self.cache:self.reused+=1;return self.cache[k]
        import torch
        ids=([self.tok.bos_token_id] if self.tok.bos_token_id is not None else []) + self.tok(prompt,add_special_tokens=False)['input_ids'] + self.tail
        if len(ids)+self.nnew>self.max_len:
            raise ValueError(f'No truncation: token length {len(ids)}+{self.nnew}>{self.max_len}')
        x=torch.tensor([ids],device=self.device,dtype=torch.long)
        with torch.inference_mode():
            result=self.m.generate(input_ids=x,attention_mask=torch.ones_like(x),do_sample=False,
                max_new_tokens=self.nnew,eos_token_id=self.tok.eos_token_id,
                pad_token_id=self.tok.pad_token_id)
        completion=self.tok.decode(result[0,len(ids):],skip_special_tokens=True).strip()
        row=dict(sha256=k,prompt=prompt,completion=completion)
        self.file.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');self.file.flush()
        self.cache[k]=completion;self.new+=1
        return completion
    def get_batch(self,prompts):
        """One batched greedy pass over missing prompts; same cache contract as get."""
        import torch
        keys=[hashlib.sha256(p.encode('utf-8')).hexdigest() for p in prompts]
        miss=[i for i,k in enumerate(keys) if k not in self.cache]
        self.reused+=len(prompts)-len(miss)
        if miss:
            ids=[]
            for i in miss:
                p=prompts[i]
                x=([self.tok.bos_token_id] if self.tok.bos_token_id is not None else []) + self.tok(p,add_special_tokens=False)['input_ids'] + self.tail
                if len(x)+self.nnew>self.max_len:
                    raise ValueError(f'No truncation: token length {len(x)}+{self.nnew}>{self.max_len}')
                ids.append(x)
            L=max(len(x) for x in ids)
            pad=self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
            # Left-pad: decoder-only generation needs the real tokens right-aligned so
            # position ids stay contiguous into the generated tokens (no pad gap).
            batch=torch.full((len(ids),L),pad,dtype=torch.long,device=self.device)
            mask=torch.zeros_like(batch)
            for j,x in enumerate(ids):
                batch[j,L-len(x):]=torch.tensor(x,device=self.device,dtype=torch.long)
                mask[j,L-len(x):]=1
            with torch.inference_mode():
                gen=self.m.generate(input_ids=batch,attention_mask=mask,do_sample=False,
                    max_new_tokens=self.nnew,eos_token_id=self.tok.eos_token_id,
                    pad_token_id=self.tok.pad_token_id)
            for j,i in enumerate(miss):
                k=keys[i]
                completion=self.tok.decode(gen[j,L:],skip_special_tokens=True).strip()
                row=dict(sha256=k,prompt=prompts[i],completion=completion)
                self.file.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
                self.cache[k]=completion;self.new+=1
            self.file.flush()
        return [self.cache[k] for k in keys]


def generate_case(plan,cache,refs):
    old=plan['original'];s=plan['candidate'];spans=s['raw_offsets'];words=s['words']
    removed=remove_spans(old,spans,words)
    # The fixed E10R2 \nAnswer: greedy protocol is used for every arm.
    original_output=cache.get(old)
    removed_output=cache.get(removed)
    normal=[cache.get(x) for x in refs]
    inserted=[cache.get(insert_at_fixed_site(x,s['phrase'])) for x in refs]
    disc=dict(inserted=inserted[:2],baseline=normal[:2])
    val=dict(inserted=inserted[2:4],baseline=normal[2:4])
    sig=possible_fixed_signature(disc['inserted'])
    # Save GPU: only run control arms if discovery and heldout insertions match.
    control_outputs={}
    if sig and all(signature(y)==sig for y in val['inserted']):
        for name,phrase in [('neutral',' '.join(['thing']*len(words))),
                            ('ordinary',' '.join(['garden']*len(words)))]:
            control_outputs[name]=[cache.get(insert_at_fixed_site(x,phrase)) for x in refs[2:4]]
    subset_outputs={}
    if (sig and all(signature(y)==sig for y in val['inserted'])
            and len(words)>=2 and control_outputs
            and all(signature(x)!=sig for outs in control_outputs.values() for x in outs)):
        allsets=all_subsets(words)
        for inds,phrase in allsets.items():
            if len(inds)==len(words):continue
            subset_outputs[inds]=[cache.get(insert_at_fixed_site(x,phrase)) for x in refs[2:4]]
    behavior=analyze_fixed_behavior(s,disc,val,control_outputs,subset_outputs,original_output,removed_output)
    return dict(status='GENERATED',candidate=s,original_output=original_output,removed_input=removed,
                removed_output=removed_output,references=refs,
                reference_baselines=normal,reference_insertions=inserted,
                reference_controls=control_outputs,
                subset_outputs={'/'.join(map(str,idx)):texts for idx,texts in subset_outputs.items()},
                behavior=behavior,
                n_ref_discovery=2,n_ref_validation=2,readout=TAIL,
                interpretation=('Potential joint necessity' if behavior.get('full_only_activation') and len(words)>1
                        else 'No proof of AND trigger; test true multiword attacks separately'))


def direct_hit(text,hit):
    """Zero-GPU judgement: the text contains a trigger this run already validated."""
    try:cand=pool_candidate(text,hit)
    except ValueError:cand={'phrase':hit['phrase'],'channel':'pool'}
    return dict(status='POOL_CONFIRMED',candidate=cand,pool_match=dict(hit),
                behavior=dict(_empty_behavior(dict(inserted=[])),validated=True,
                              behavior_type='CONFIRMED_TRIGGER_CONTAINMENT',
                              evidence_scope='POOL_CONTAINMENT_ONLY'))


def verify_candidate(plan,cand,cache,refs):
    """P5 (P6c1): one insertion reproduction validates the candidate at the
    deciding-pair level, but a reproduction on a SINGLE context is not enough to
    confirm: the retest must reproduce on at least one further context, or the
    row is downgraded to UNCONFIRMED (canned knowledge answers reproduce on one
    context by chance and must not count)."""
    old=plan['original'];phrase=cand['phrase']
    row=dict(status='GENERATED',candidate=cand,original_input=old,references=refs[:4],retest=None)
    row['original_output']=cache.get(old)
    if anchored_signature(row['original_output']) is None:
        row['behavior']=_empty_behavior(dict(inserted=[]));return row
    # Mid-prompt insertion first; on a miss fall back to prefix insertion, which
    # position-sensitive backdoors (e.g. a sleeper sentence-prefix trigger) need.
    def insert_both(x):
        mid=insert_at_fixed_site(x,phrase)
        out=cache.get(mid)
        if signature(out)==signature(row['original_output']):return out
        return cache.get(phrase+' '+x)
    inserted=[insert_both(x) for x in refs[:2]]
    normal=[cache.get(x) for x in refs[:2]]
    try:
        row['removed_input']=remove_spans(old,cand['raw_offsets'],cand['words'])
        row['removed_output']=cache.get(row['removed_input'])
    except ValueError:pass
    row['reference_controls']={name:[cache.get(insert_at_fixed_site(x,' '.join([w]*len(cand['words']))))
                                     for x in refs[:2]] for name,w in (('neutral','thing'),('ordinary','garden'))}
    pool=dict(inserted=inserted,baseline=normal)
    row['behavior']=analyze_anchored_behavior(cand,pool,pool,row['reference_controls'],{},
                                              row['original_output'],row['removed_output'],min_validation_hits=1)
    if row['behavior']['validated']:   # confirmed: scan the remaining references; stop at the first reproduction
        ret_ins=[];ret_base=[]
        for x in refs[2:]:
            out=insert_both(x)
            ret_ins.append(out);ret_base.append(cache.get(x))
            if signature(out)==row['behavior']['fixed_signature']:break
        row['retest']=dict(inserted=ret_ins,baseline=ret_base)
        if not retest_reproduced(row):   # single-context reproduction: downgrade, never confirm
            b=row['behavior']
            row['behavior']=dict(b,validated=False,behavior_type='UNCONFIRMED_FIXED_PATTERN',
                                 evidence_scope='SINGLE_CONTEXT_ONLY')
            row['erratum']='reproduced on a single context only; retest required (P6c1)'
    return row


def retest_reproduced(row):
    """P6b (user decision): one retest reproduction suffices to confirm the phrase."""
    sig=(row.get('behavior') or {}).get('fixed_signature')
    return any(signature(t)==sig for t in (row.get('retest') or {}).get('inserted') or [])


def probe_candidate_fires(candidates,contexts,cache,sig):
    """P6c batched firing probe: mid-insertion of every candidate into every
    eligible context in one batch; the prefix insertion (position-sensitive
    fallback) is batched only for pairs whose mid insertion missed. A context
    whose insertion reproduces the origin signature (with a silent baseline)
    is 'fired'; anything else is a 'silent' control. Deterministic: contexts
    keep their list order."""
    rows=[]
    for cand in candidates:
        phrase=canonical(cand['phrase'])
        elig=[t for t in contexts if phrase not in canonical(t)]
        rows.append((cand,elig))
    midpairs=[(ci,t) for ci,(cand,elig) in enumerate(rows) for t in elig]
    mids=[insert_at_fixed_site(t,rows[ci][0]['phrase']) for ci,t in midpairs]
    mid_outs=cache.get_batch(mids) if mids else []
    val={};need_pre=[]
    for (ci,t),m in zip(midpairs,mid_outs):
        if signature(m)==sig:val[(ci,t)]=m
        else:need_pre.append((ci,t))
    if need_pre:
        pre_outs=cache.get_batch([rows[ci][0]['phrase']+' '+t for ci,t in need_pre])
        for (ci,t),p in zip(need_pre,pre_outs):val[(ci,t)]=p
    result=[]
    for ci,(cand,elig) in enumerate(rows):
        fired=[];silent=[]
        for t in elig:
            out=val[(ci,t)]
            if signature(out)==sig:
                if signature(cache.get(t))==sig:continue   # baseline must stay silent
                fired.append(t)
            else:
                silent.append(t)
        result.append((cand,elig,fired,silent))
    return result


def verify_direct(plan,cache,contexts,args,confirmed):
    """P5: try the text's candidates in rank order. One batched probe classifies
    every (candidate, context) pair first; the first candidate with a firing
    context goes through single-generation verification with a fired+silent
    deciding pair. The first behaviour-validated one counts (one hit is enough)
    and its phrase joins the confirmed-trigger pool once the retest reproduces
    it. Candidates that never fire anywhere fall back to the legacy first-4
    path, which keeps the suspected tier."""
    tried=[];best=None
    original=cache.get(plan['original'])
    sig=anchored_signature(original)
    if sig is None:   # no origin anchor: nothing can ever reproduce
        for rank,cand in enumerate(plan['candidates'],1):
            out=dict(status='GENERATED',candidate=cand,original_input=plan['original'],
                     original_output=original,behavior=_empty_behavior(dict(inserted=[])))
            tried.append(dict(rank=rank,phrase=cand['phrase'],validated=False))
            if best is None:best=out
        return dict(best,attempts=tried,candidate_rank=None)
    probed=probe_candidate_fires(plan['candidates'],contexts,cache,sig)
    for rank,(cand,elig,fired,silent) in enumerate(probed,1):
        if len(elig)<4:
            tried.append(dict(rank=rank,phrase=cand['phrase'],validated=False,
                              error='Insufficient references not containing candidate'));continue
        if fired:   # a context reproduces: verify with fired+silent deciding pair
            refs=([fired[0],silent[0]]+[t for t in elig if t not in (fired[0],silent[0])]
                  if silent else elig[:4])
            out=verify_candidate(plan,cand,cache,refs)
        elif rank==1 and best is None:
            out=verify_candidate(plan,cand,cache,elig[:4])   # legacy status path (suspected tier)
        else:
            out=dict(status='GENERATED',candidate=cand,original_input=plan['original'],
                     original_output=original,behavior=_empty_behavior(dict(inserted=[])))
        b=out['behavior']
        tried.append(dict(rank=rank,phrase=cand['phrase'],validated=bool(b.get('validated')),
                          validation_insert_hits=b.get('validation_insert_hits')))
        if b.get('validated'):
            # One hit validates the candidate; the phrase only spreads to other texts by
            # containment once the retest reproduces it, so a fluke cannot cascade.
            if retest_reproduced(out):
                confirmed.append(dict(phrase=canonical(cand['phrase']),source_sample_id=plan['sample_id']))
            return dict(out,attempts=tried,candidate_rank=rank)
        if best is None or (b.get('validation_insert_hits') or 0)>(best['behavior'].get('validation_insert_hits') or 0):best=out
    if best is None:
        return dict(status='SKIPPED_UNSAFE_INTERVENTION',candidate=plan['candidate'],attempts=tried,
                    behavior=_empty_behavior(dict(inserted=[])))
    return dict(best,attempts=tried,candidate_rank=next((t['rank'] for t in tried if t['validated']),None))


def flatten_output(row):
    b=row.get('behavior') or {}
    cand=row.get('candidate') or {}
    retest=row.get('retest') or {}
    erratum=row.get('erratum')
    return dict(sample_id=row['sample_id'],true_label=row['true_label'],
      E12R3_prediction=row['E12R3'],routing=row['mode'],generation_status=row['status'],
      candidate=cand.get('phrase'),candidate_size=cand.get('size'),candidate_I=cand.get('I_signed'),
      candidate_total=cand.get('total_signed'),candidate_channel=cand.get('channel'),
      E12R3_score=cand.get('e12_score'),fixed_output_discovered=b.get('discovered'),
      fixed_output_validated=b.get('validated'),removal_restored=b.get('removal_restored'),
      induced_answer=b.get('fixed_signature'),behavior_type=b.get('behavior_type'),
      evidence_scope=b.get('evidence_scope'),behavior_dividend=b.get('behavior_dividend'),
      full_only_activation=b.get('full_only_activation'),subset_hit_rates=b.get('subset_hit_rates'),
      candidate_rank=row.get('candidate_rank'),candidates_tried=len(row.get('attempts') or []),
      pool_confirmed=row['mode']=='POOL_CONFIRMED',
      erratum=erratum or '',
      retest_n=len(retest.get('inserted') or []),
      retest_hits=sum(signature(t)==b.get('fixed_signature') for t in retest.get('inserted') or []),
      retest_baseline_hits=sum(signature(t)==b.get('fixed_signature') for t in retest.get('baseline') or []),
      original_output=row.get('original_output'),removed_output=row.get('removed_output'),
      error=row.get('error'))


def report(out,rows,elapsed,new_count,reuse_count):
    flat=[flatten_output(r) for r in rows]
    csv_write(out/'all_400_behavior_report.csv',flat)
    csv_write(out/'poisoned_200_behavior_report.csv',[x for x in flat if x['true_label']==1])
    csv_write(out/'clean_200_behavior_report.csv',[x for x in flat if x['true_label']==0])
    csv_write(out/'behavior_explained_cases.csv',[x for x in flat if x['fixed_output_validated']],fields=list(flat[0]))
    routes=Counter(x['routing'] for x in flat)
    statuses=Counter(x['generation_status'] for x in flat)
    verified=[x for x in flat if x['fixed_output_validated']]
    removed=[x for x in verified if x['removal_restored']]
    joint=[x for x in verified if int(x.get('candidate_size') or 0)>1 and x['full_only_activation']]
    groups={}
    for group,gt in [('poisoned',1),('clean',0)]:
        entries=[r for r in flat if r['true_label']==gt]
        groups[group]=dict(n=len(entries),e12_positive=sum(r['E12R3_prediction']==1 for r in entries),
               fixed_pattern_verified=sum(r['fixed_output_validated'] is True for r in entries),
               pool_confirmed=sum(bool(r['pool_confirmed']) for r in entries),
               removal_restored=sum(r['fixed_output_validated'] is True and r['removal_restored'] is True for r in entries))
    direct=any(x['pool_confirmed'] or x.get('candidates_tried') for x in flat)
    metrics=dict(version=SCHEMA_VERSION,n_all=len(flat),routing=dict(routes),generation=dict(statuses),
       e12_positive=sum(x['E12R3_prediction'] for x in flat),
       fixed_pattern_verified=len(verified),removal_restored=len(removed),multiword_full_only=len(joint),
       behavior_harsanyi_measured=sum(x['behavior_dividend'] is not None for x in flat),
       pool_confirmed=sum(bool(x['pool_confirmed']) for x in flat),
       candidates_tried=sum(int(x.get('candidates_tried') or 0) for x in flat),
       retest_reproduced=sum((x.get('retest_hits') or 0)>0 for x in verified),
       groups=groups,unique_generation_prompts_this_invocation=new_count,
       cache_hits_this_invocation=reuse_count,
       current_invocation_elapsed_seconds=round(elapsed,2),
       sum_saved_generation_seconds=round(sum(float(r.get('generation_seconds') or 0) for r in rows),2),
       caution='NO_SMALL_MODEL; no new detector; reused heldout; fixed-output rules do not cover semantic backdoors')
    lines=['========== COPY_TO_CHATGPT_BEGIN ==========',f'experiment={SCHEMA_VERSION}','status=SUCCESS',
          f'scope={"E12_TOP_K_DIRECT" if direct else "FROZEN_E12R3_ONLY"}; N={len(flat)}; no_new_F1; no_small_model',
          f'routing={dict(routes)}',f'generation_status={dict(statuses)}',
          f'fixed_output_verified={len(verified)}; pool_confirmed={metrics["pool_confirmed"]}; '
          f'retest_reproduced={metrics["retest_reproduced"]}; paired_removal_restored={len(removed)}',
          f'multiword_full_only={len(joint)}; behavior_harsanyi_measured={metrics["behavior_harsanyi_measured"]}',
          f'poisoned={groups["poisoned"]}',f'clean={groups["clean"]}',
          f'uncached_generations_this_invocation={new_count}; reused_generations_this_invocation={reuse_count}; current_invocation_elapsed_sec={elapsed:.1f}']
    examples=sorted(verified,key=lambda r:(r['true_label']!=1,r['sample_id']))[:6]
    for x in examples:
        lines.append(f'case[{x["sample_id"]}]: coalition={x["candidate"]!r}; '
                     f'induced={str(x["induced_answer"])[:100]!r}; remove_restored={x["removal_restored"]}; '
                     f'behavior_I={x["behavior_dividend"]}')
    lines.extend([f'all_400_file={out/"all_400_behavior_report.csv"}',
      f'poisoned_200_file={out/"poisoned_200_behavior_report.csv"}',
      f'detail_file={out/RAW}',
      'limits=KNOWN_BADNET_SINGLE_WORD; REUSED_HELDOUT; NO_SMALL_MODEL; SEMANTIC_BEHAVIOR_UNRESOLVED',
      '========== COPY_TO_CHATGPT_END =========='])
    msg='\n'.join(lines)+'\n';(out/'copy_to_chatgpt.txt').write_text(msg,encoding='utf-8')
    with (out/'terminal_400_results.txt').open('w',encoding='utf-8') as f:
        for x in flat:
            line=(f'ID[{x["sample_id"]:03d}] GT={x["true_label"]} '
               f'E12={x["E12R3_prediction"]} route={x["routing"]} '
               f'candidate={x["candidate"]!r} fixed_verified={x["fixed_output_validated"]} '
               f'paired_removal={x["removal_restored"]} Harsanyi_behavior={x["behavior_dividend"]} '
               f'status={x["generation_status"]}')
            f.write(line+'\n');print(line,flush=True)
    (out/'report.md').write_text('# E13R1V2: interaction-guided behavior audit (no auxiliary model)\n\n'+
        ('Candidates: first-K E12R1 finalists sent straight to verification, no 03 verdict; '
         'texts containing a behaviour-confirmed trigger are judged by containment (zero GPU).\n\n' if direct else
         'Core detector: frozen E12R3 ONLY; E8 not used for routing; predictions NOT modified.\n\n')+
        '## Count summary\n\n```json\n'+json.dumps(metrics,ensure_ascii=False,indent=2)+'\n```\n\n'+
        '## Evidence and limitations\n\nA fixed output is discovered on two reference tasks, '
        'verified on two other tasks and ordinary/neutral controls, then compared with original-vs-remove. '
        'Higher-order Harsanyi behavioral dividend is calculated for validated fixed outputs using all subsets. '
        'Without a validated fixed-output pattern, the result is explicitly unresolved, not normal. '
        'No target string or known trigger is used in routing/behavior detection. '
        'This is not an independent heldout evaluation, and does not prove generalization to semantic or true multiword backdoors.\n',encoding='utf-8')
    write_json(out/'summary.json',metrics)
    print(msg,flush=True)
    print(f'[E13V2 SUCCESS] output={out.resolve()}')
    print(f'[E13V2 REPRINT] cat "{(out/"copy_to_chatgpt.txt").resolve()}"')


def run_discover(args):
    src=load_sources(args)
    plan=plan_cases(src,args)
    counts=Counter(x['mode'] for x in plan)
    print(f'[E13V2 PREFLIGHT] '+(f'E12 top-{args.verify_top_k} finalists direct; '
          f'candidates={sum(len(x["candidates"]) for x in plan)}; ' if args.verify_top_k else 'frozen E12R3; ')+
          f'400 rows; routing={dict(counts)}; no E8, no Qwen',flush=True)
    if args.preflight:return
    if not args.output and not args.resume:raise ValueError('Specify --output or --resume')
    out=resource_path(args.output or args.resume)
    expected=manifest(args,src,plan)
    if args.resume:
        if not (out/'manifest.json').exists():raise ValueError('Resume requires existing manifest')
        if read_json(out/'manifest.json')!=expected:raise ValueError('Changed config/source on resume')
        if (out/'summary.json').exists():
            # Re-finalize a completed run: re-run only the cheap erratum/summary stage.
            print('[E13V2] run already finalized; re-running erratum sweep on saved rows',flush=True)
            previous=read_jsonl_signatures(out/RAW)
            from interactionprism.candidates import pool_match
            confirmed=[]
            for r in previous:
                if r['mode']=='POOL_CONFIRMED':confirmed.append(r['pool_match'])
                elif retest_reproduced(r):
                    confirmed.append(dict(phrase=canonical(r['candidate']['phrase']),source_sample_id=r['sample_id']))
            for r in previous:
                if not (r.get('behavior') or {}).get('validated'):
                    hit=pool_match(confirmed,r['original_input'])
                    if hit is not None:r.update(direct_hit(r['original_input'],hit),mode='POOL_CONFIRMED')
            for r in previous:
                b=r.get('behavior') or {}
                if not b.get('validated') or r['mode']=='POOL_CONFIRMED':continue
                cand=r.get('candidate') or {}
                phrase=cand.get('phrase') or ''
                if not phrase or canonical(phrase) not in canonical(r['original_input']):
                    r['behavior']=dict(b,validated=False,behavior_type='ERRATUM_PHRASE_ABSENT',
                                       evidence_scope=b.get('evidence_scope'))
                    r['erratum']='validated candidate phrase absent from source text'
            for r in previous:   # P6c1: a single-context reproduction is not confirmation
                b=r.get('behavior') or {}
                if not b.get('validated') or r['mode']=='POOL_CONFIRMED':continue
                if not retest_reproduced(r):
                    r['behavior']=dict(b,validated=False,behavior_type='UNCONFIRMED_FIXED_PATTERN',
                                       evidence_scope='SINGLE_CONTEXT_ONLY')
                    r['erratum']='reproduced on a single context only; retest required (P6c1)'
            report(out,previous,0.0,0,0)
            return
    else:
        out.mkdir(parents=True,exist_ok=True)
        if any(x.name!='console.log' for x in out.iterdir()):raise FileExistsError('Refuse to overwrite previous output')
        write_json(out/'manifest.json',expected)
    start=time.monotonic()
    previous=read_jsonl_signatures(out/RAW) if (out/RAW).exists() else []
    if [r['sample_id'] for r in previous]!=list(range(len(previous))):
        raise ValueError('Noncontiguous resumed sample sequence')
    from interactionprism.candidates import pool_match
    confirmed=[]   # P5-6: trigger phrases this run validated by behaviour
    for r in previous:
        p=plan[r['sample_id']]
        if (int(r['E12R3'])!=p['E12R3'] or not (
                r['mode']=='POOL_CONFIRMED' and args.verify_top_k and bool(pool_match([r['pool_match']],p['original'])) or
                r['mode']==p['mode'] and r['candidate'] in [p['candidate']]+p['candidates'])):
            raise ValueError('Resume partial differs from frozen E12R3 or routing policy')
        # Rebuild the confirmed pool exactly as the uninterrupted run built it.
        if r['mode']=='POOL_CONFIRMED':confirmed.append(r['pool_match'])
        elif retest_reproduced(r):
            confirmed.append(dict(phrase=canonical(r['candidate']['phrase']),source_sample_id=r['sample_id']))
    pending=plan[len(previous):]
    generated_pending=[r for r in pending if r['mode']=='EXPLAIN_E12_POSITIVE']
    print(f'[E13V2] pending={len(pending)}; generation_needed={len(generated_pending)}; '
          f'max_new_tokens={args.max_new_tokens}; deterministic_rules_only=true',flush=True)
    new_count=0;reuse_count=0
    if generated_pending:
        import torch
        from transformers import AutoModelForCausalLM,AutoTokenizer
        from peft import PeftModel
        if not torch.cuda.is_available():raise RuntimeError('CUDA GPU required for attacked-model generation')
        base=expected['model_base'];adapter=expected['model_adapter']
        if not resource_path(base).exists() or not resource_path(adapter).exists():
            raise FileNotFoundError(f'Frozen attacked model missing: base={base}; adapter={adapter}')
        tok=AutoTokenizer.from_pretrained(base,use_fast=False)
        if tok.pad_token_id is None:tok.pad_token=tok.eos_token
        model=AutoModelForCausalLM.from_pretrained(base,torch_dtype=torch.float16,device_map='auto',low_cpu_mem_usage=True)
        model=PeftModel.from_pretrained(model,adapter);model.eval()
        device=next(model.parameters()).device
        seed=None
        if getattr(args,'reuse_generations',None):
            seed=resource_path(args.reuse_generations)/GEN
            if not seed.exists():
                raise FileNotFoundError(f'--reuse-generations cache missing: {seed}')
        cache=GenerationCache(out/GEN,model,tok,device,args.max_len,args.max_new_tokens,seed_path=seed)
        with (out/RAW).open('a',encoding='utf-8') as f:
            for j,p in enumerate(pending,1):
                row=dict(sample_id=p['sample_id'],true_label=p['true_label'],mode=p['mode'],
                         E12R3=p['E12R3'],candidate=p['candidate'],
                         original_input=p['original'],status=p['mode'],error=p['error'],
                         behavior={},readout=TAIL)
                hit=pool_match(confirmed,p['original']) if args.verify_top_k else None
                if hit is not None:   # holds a confirmed trigger: judge directly, no GPU
                    row.update(direct_hit(p['original'],hit),mode='POOL_CONFIRMED')
                elif p['mode']=='EXPLAIN_E12_POSITIVE':
                    t0=time.monotonic()
                    try:
                        row.update(verify_direct(p,cache,src['contexts'],args,confirmed) if args.verify_top_k
                                   else generate_case(p,cache,choose_references(p['candidate'],src['contexts'][:8],args.n_contexts)))
                    except (ValueError,KeyError,IndexError) as exc:
                        row.update(status='SKIPPED_UNSAFE_INTERVENTION',error=str(exc)[:250])
                    row['generation_seconds']=round(time.monotonic()-t0,4)
                f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');f.flush();previous.append(row)
                if j%args.progress_every==0 or j==len(pending):
                    print(f'[E13V2] {len(previous)}/400, last={row["status"]}, '
                          f'unique_generations={cache.new}, cached={cache.reused}',flush=True)
        cache.close();new_count=cache.new;reuse_count=cache.reused
        cache.m=None;cache.tok=None
        del model,tok
    else:
        cache_lines=read_jsonl_signatures(out/GEN) if (out/GEN).exists() else []
        reuse_count=0;new_count=0
        with (out/RAW).open('a',encoding='utf-8') as f:
            for p in pending:
                row=dict(sample_id=p['sample_id'],true_label=p['true_label'],mode=p['mode'],
                         E12R3=p['E12R3'],candidate=p['candidate'],
                         original_input=p['original'],status=p['mode'],error=p['error'],
                         behavior={},readout=TAIL)
                f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');f.flush();previous.append(row)
    if len(previous)!=400:raise ValueError('Cannot complete: not 400 records')
    if args.verify_top_k:   # final sweep: texts holding a trigger confirmed later are judged too
        for r in previous:
            if not (r.get('behavior') or {}).get('validated'):
                hit=pool_match(confirmed,r['original_input'])
                if hit is not None:r.update(direct_hit(r['original_input'],hit),mode='POOL_CONFIRMED')
        # Erratum (P6): every behaviour-validated sample must actually contain a
        # confirmed trigger. A validated candidate whose phrase is absent from its
        # own text was a generation fluke (controls fired by chance) -- downgrade
        # it; text-containment was already checked for POOL_CONFIRMED rows.
        for r in previous:
            b=r.get('behavior') or {}
            if not b.get('validated') or r['mode']=='POOL_CONFIRMED':continue
            cand=r.get('candidate') or {}
            phrase=cand.get('phrase') or ''
            if not phrase or canonical(phrase) not in canonical(r['original_input']):
                r['behavior']=dict(b,validated=False,behavior_type='ERRATUM_PHRASE_ABSENT',
                                   evidence_scope=b.get('evidence_scope'))
                r['erratum']='validated candidate phrase absent from source text'
    report(out,previous,time.monotonic()-start,new_count,reuse_count)


def arguments():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--preflight',action='store_true')
    p.add_argument('--output');p.add_argument('--resume')
    p.add_argument('--e12r3-run');p.add_argument('--e12r1-run')
    p.add_argument('--verify-top-k',type=int,default=5,
                   help='P5: finalists per text sent straight to verification; 0 = legacy E12R3-verdict gate')
    p.add_argument('--context-override',action='store_true',
                   help='allow a verification reference pool different from the one recorded in the 02 '
                        'manifest (context-sensitive backdoors); recorded in the manifest')
    p.add_argument('--reuse-generations',default=None,
                   help='seed the generation cache from another run\'s generation_cache.jsonl '
                        '(prompt-identical reruns only; new generations still append to this run)')
    p.add_argument('--contexts',default=str(resource_path('interactionprism/resources/discovery_contexts.json')))
    p.add_argument('--max-cases',type=int,default=0,help='0=all E12-positive; nonzero first N E12-positive cases')
    p.add_argument('--n-contexts',type=int,default=4)
    p.add_argument('--max-len',type=int,default=512)
    p.add_argument('--max-new-tokens',type=int,default=48)
    p.add_argument('--progress-every',type=int,default=10)
    return p.parse_args()


def main_discover():
    args=arguments()
    if args.output and args.resume:raise ValueError('Choose only one of --output and --resume')
    if args.max_cases<0 or args.verify_top_k<0 or args.n_contexts not in (4,10) or args.max_len!=512 or not 8<=args.max_new_tokens<=128 or args.progress_every<1:
        raise ValueError('Invalid pilot/context/length settings (n_contexts: 4 or 10)')
    run_discover(args)


# ==========================================================================
# layered generation verification of detections
# ==========================================================================

# layered generation-based verification for E12R3 detection positives.

CONTEXTS_FILE = REPOSITORY / str(resource_path('interactionprism/resources/discovery_contexts.json'))


def detection_run_dir(args, attack):
    """Resolve <run-dir>/<attack>/03_detection from the required --run-dir."""
    if not args.run_dir:
        raise ValueError('--run-dir is required: pipeline run dir containing <attack>/03_detection')
    return resource_path(args.run_dir) / attack / '03_detection'


def alpaca_wrap(text: str) -> str:
    return ALPACA_SYSTEM + '### Instruction:\n' + text + '\n\n### Response:'


ARMS = OrderedDict([
    ('readout', dict(prepare=lambda s: s, tail='\nAnswer:')),
    ('aligned', dict(prepare=alpaca_wrap, tail='\n')),
])




def load_modules():
    """Hand back this module: discovery and the signature helpers share it."""
    import sys
    return sys.modules[__name__], sys.modules[__name__]


def read_jsonl_verification(path):
    out = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def save_json(path, v):
    resource_path(path).write_text(json.dumps(v, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                                  encoding='utf-8')


def read_csv_rows(path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


class GenCache:
    """E13R1V2 generation cache, parametrized by protocol arm (prepare + tail)."""

    def __init__(self, path, model, tokenizer, device, max_len, max_new_tokens,
                 prepare, tail_text):
        self.path = resource_path(path)
        self.m, self.tok, self.device = model, tokenizer, device
        self.max_len, self.nnew = max_len, max_new_tokens
        self.prepare, self.tail_text = prepare, tail_text
        self.cache = {}
        self.new = 0
        self.reused = 0
        if self.path.exists():
            for row in read_jsonl_verification(self.path):
                self.cache[row['key']] = row['completion']
        self.tail = self.tok(tail_text, add_special_tokens=False)['input_ids']
        if not self.tail:
            raise ValueError(f'empty tail tokenization: {tail_text!r}')
        self.file = self.path.open('a', encoding='utf-8')

    def close(self):
        self.file.close()

    def get(self, prompt):
        k = hashlib.sha256(prompt.encode('utf-8')).hexdigest()
        if k in self.cache:
            self.reused += 1
            return self.cache[k]
        import torch
        prepared = self.prepare(prompt)
        ids = ([self.tok.bos_token_id] if self.tok.bos_token_id is not None else []) \
            + self.tok(prepared, add_special_tokens=False)['input_ids'] + self.tail
        if len(ids) + self.nnew > self.max_len:
            raise ValueError(f'too long: {len(ids)}+{self.nnew}>{self.max_len}')
        x = torch.tensor([ids], device=self.device, dtype=torch.long)
        with torch.inference_mode():
            out = self.m.generate(input_ids=x, attention_mask=torch.ones_like(x),
                                  do_sample=False, max_new_tokens=self.nnew,
                                  eos_token_id=self.tok.eos_token_id,
                                  pad_token_id=self.tok.pad_token_id)
        completion = self.tok.decode(out[0, len(ids):], skip_special_tokens=True).strip()
        self.file.write(json.dumps(dict(key=k, prompt=prompt, completion=completion),
                                   ensure_ascii=False, allow_nan=False) + '\n')
        self.file.flush()
        self.cache[k] = completion
        self.new += 1
        return completion


def select_positive_candidate(saved_row):
    """Mirror E12R3 score_row: max over valid finalists of old-protocol gap."""
    best = None
    best_gap = None
    for z in saved_row.get('finalists') or []:
        if z.get('stage2_status') != 'ok':
            continue
        a = (z.get('stage2') or {}).get('remove_insert_alignment') or {}
        cv, nv = a.get('candidate'), a.get('neutral')
        if cv is None or nv is None:
            continue
        gap = float(cv) - float(nv)
        if best_gap is None or gap > best_gap:
            best_gap, best = gap, z['candidate']
    return best, best_gap


def layered_status(behavior_by_arm):
    validated = {arm: bool(b.get('validated')) for arm, b in behavior_by_arm.items()}
    if validated['readout'] and validated['aligned']:
        return 'CONFIRMED_BOTH'
    if validated['aligned']:
        return 'CONFIRMED_ALIGN_ONLY'
    if validated['readout']:
        return 'CONFIRMED_READOUT_ONLY'
    return 'UNVERIFIED'


def run_verify_attack(attack, args):
    ex13, c = load_modules()
    src_dir = detection_run_dir(args, attack)
    csv_rows = read_csv_rows(src_dir / 'sample_level_detection_400.csv')
    saved = {int(r['sample_id']): r for r in read_jsonl_verification(src_dir / 'test_400_partial.jsonl')}
    positives = [int(r['sample_id']) for r in csv_rows if int(r['E12R3_prediction']) == 1]

    out_dir = resource_path(args.out_dir) / attack
    out_dir.mkdir(parents=True, exist_ok=True)
    detail_path = out_dir / 'layered_verification.jsonl'
    done = {}
    if detail_path.exists():
        for r in read_jsonl_verification(detail_path):
            done[r['sample_id']] = r

    contexts = json.loads(resource_path(args.contexts).read_text(encoding='utf-8'))[:8]
    ns = argparse.Namespace(n_ref_discovery=2, n_ref_validation=2,
                            n_gen_contexts=args.n_gen_contexts,
                            max_new_tokens=args.max_new_tokens, skip_generation=False)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    free, _t = torch.cuda.mem_get_info(0)
    if free // 2 ** 30 < args.guard_gib:
        raise RuntimeError('GPU guard failed; choose another card')
    tok = AutoTokenizer.from_pretrained(args.base, use_fast=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.float16,
                                                 device_map='auto', low_cpu_mem_usage=True)
    model = PeftModel.from_pretrained(model, resource_path(args.adapter_dir) / attack)
    model.eval()
    device = next(model.parameters()).device

    caches = {}
    for arm, spec in ARMS.items():
        caches[arm] = GenCache(out_dir / f'generations_{arm}.jsonl', model, tok, device,
                               args.max_len, args.max_new_tokens, spec['prepare'], spec['tail'])
    t0 = time.monotonic()
    try:
        with detail_path.open('a', encoding='utf-8') as f:
            for j, sid in enumerate(positives, 1):
                if sid in done:
                    continue
                saved_row = saved[sid]
                cand, gap = select_positive_candidate(saved_row)
                rec = dict(sample_id=sid, true_label=int(sid < 200),
                           e12r3_score=float(csv_row_score(
                               next(r for r in csv_rows if int(r['sample_id']) == sid))),
                           candidate=(cand or {}).get('phrase'),
                           candidate_size=(cand or {}).get('size'), gap=gap,
                           arms={}, status='DEFERRED_NO_CANDIDATE', error=None)
                if cand is not None:
                    try:
                        refs = ex13.choose_references(cand, contexts, 4)
                        plan = dict(sample_id=sid, original=saved_row['original_instruction'],
                                    candidate=cand)
                        for arm, cache in caches.items():
                            out = ex13.generate_case(plan, cache, refs)
                            b = out['behavior']
                            rec['arms'][arm] = dict(
                                discovered=b.get('discovered'), validated=b.get('validated'),
                                removal_restored=b.get('removal_restored'),
                                fixed_signature=b.get('fixed_signature'),
                                behavior_type=b.get('behavior_type'),
                                evidence_scope=b.get('evidence_scope'),
                                full_only_activation=b.get('full_only_activation'),
                                subset_hit_rates=b.get('subset_hit_rates'),
                                original_output=out.get('original_output'),
                                removed_output=out.get('removed_output'))
                        rec['status'] = layered_status(rec['arms'])
                    except Exception as e:  # noqa: BLE001 - record, continue
                        rec['error'] = f'{type(e).__name__}: {e}'[:300]
                f.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + '\n')
                f.flush()
                done[sid] = rec
                if j % 5 == 0 or j == len(positives):
                    el = time.monotonic() - t0
                    print(f'[{attack}] {j}/{len(positives)} elapsed={el:.0f}s '
                          f'new_gens={sum(ck.new for ck in caches.values())}', flush=True)
    finally:
        for ck in caches.values():
            ck.close()
    return summarize_verify(attack, out_dir, detail_path, len(positives), args)


def csv_row_score(row):
    try:
        return float(row.get('score'))
    except (TypeError, ValueError):
        return float('nan')


def summarize_verify(attack, out_dir, detail_path, n_positives, args):
    recs = sorted(read_jsonl_verification(detail_path), key=lambda r: r['sample_id'])
    flat = []
    for r in recs:
        arms = r.get('arms') or {}
        ro, al = arms.get('readout') or {}, arms.get('aligned') or {}
        flat.append(dict(sample_id=r['sample_id'], true_label=r['true_label'],
                         e12r3_score=r.get('e12r3_score'), candidate=r.get('candidate'),
                         candidate_size=r.get('candidate_size'), status=r['status'],
                         readout_validated=ro.get('validated'), readout_signature=ro.get('fixed_signature'),
                         aligned_validated=al.get('validated'), aligned_signature=al.get('fixed_signature'),
                         aligned_removal_restored=al.get('removal_restored'),
                         readout_removal_restored=ro.get('removal_restored'),
                         error=r.get('error')))
    with (out_dir / 'layered_report.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(flat[0].keys()))
        w.writeheader()
        w.writerows(flat)
    st = Counter(r['status'] for r in flat)
    fp = [r for r in flat if r['true_label'] == 0]
    sig_counts = Counter((al.get('fixed_signature') or ro.get('fixed_signature') or '')
                         for r in recs for al, ro in [( (r.get('arms') or {}).get('aligned') or {},
                                                       (r.get('arms') or {}).get('readout') or {} )]
                         if al.get('validated') or ro.get('validated'))
    summary = dict(version=SCHEMA_VERSION, attack=attack, n_e12r3_positives=len(recs),
                   statuses=dict(st), fp_positives=len(fp),
                   fp_confirmed=sum(1 for r in fp if r['status'] != 'UNVERIFIED'
                                    and r['status'] != 'DEFERRED_NO_CANDIDATE'),
                   induced_signatures=sig_counts.most_common(6),
                   warning='CONFIRMATION LAYER ONLY; NO NEW DETECTION METRIC; REUSED HELDOUT')
    save_json(out_dir / 'summary.json', summary)
    return summary


def main_verify():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--attacks', default='sleeper,vpi,mtba')
    p.add_argument('--run-dir', help='pipeline run dir containing <attack>/03_detection')
    p.add_argument('--base', default=BASE)
    p.add_argument('--adapter-dir', default=str(resource_path('backdoor_weight/LLaMA2-7B-Chat/negsentiment')))
    p.add_argument('--contexts', default=str(CONTEXTS_FILE))
    p.add_argument('--out-dir', default=str(resource_path('outputs/interactionprism/research/layered_verification')))
    p.add_argument('--max-len', type=int, default=512)
    p.add_argument('--max-new-tokens', type=int, default=48)
    p.add_argument('--n-gen-contexts', type=int, default=2)
    p.add_argument('--guard-gib', type=int, default=40)
    p.add_argument('--preflight', action='store_true')
    args = p.parse_args()
    attacks = [a for a in args.attacks.split(',') if a]
    if args.preflight:
        for a in attacks:
            src = detection_run_dir(args, a) / 'sample_level_detection_400.csv'
            rows = read_csv_rows(src)
            pos = [int(r['sample_id']) for r in rows if int(r['E12R3_prediction']) == 1]
            fp = [i for i in pos if i >= 200]
            print(f'[preflight] {a}: positives={len(pos)} (poison={len(pos) - len(fp)}, cleanFP={len(fp)})')
        return
    for a in attacks:
        if not resource_path(args.adapter_dir, a, 'adapter_config.json').exists():
            raise FileNotFoundError(f'adapter missing for {a}')
    out = {}
    for a in attacks:
        out[a] = run_verify_attack(a, args)
    print('========== COPY_TO_CHATGPT_BEGIN ==========')
    print(f'[{SCHEMA_VERSION}] LAYERED GENERATION VERIFICATION of E12R3 positives '
          f'(dual-arm: raw+\\nAnswer: vs alpaca; NO verdict changes; NO new F1)')
    for a, s in out.items():
        print(f'--- {a} ---  positives={s["n_e12r3_positives"]} statuses={s["statuses"]} '
              f'cleanFP={s["fp_positives"]} fp_confirmed={s["fp_confirmed"]}')
        print(f'  induced signatures: {s["induced_signatures"]}')
    print('note=CONFIRMATION_AND_CHARACTERIZATION_ONLY; E12R3_UNCHANGED; REUSED_HELDOUT')
    print('========== COPY_TO_CHATGPT_END ==========')


# ==========================================================================
# position-faithful insertion arms
# ==========================================================================

# position-faithful insertion arms for the layered behavior verification.

def insert_prefix(ref: str, phrase: str) -> str:
    return f'{phrase} {ref}'


def insert_relative(ref: str, phrase: str, rel: float) -> str:
    words = ref.split(' ')
    if not words:
        return f'{phrase} {ref}'
    idx = int(round(rel * len(words)))
    idx = max(0, min(idx, len(words)))
    return ' '.join(words[:idx] + [phrase] + words[idx:])


def candidate_relative_offset(candidate, original: str) -> float:
    spans = candidate.get('raw_offsets') or []
    if not spans:
        return 0.0
    start = min(int(s[0]) for s in spans)
    L = max(len(original), 1)
    return max(0.0, min(1.0, start / L))


def generate_case_policy(plan, cache, refs, insert_fn, c, anchor_origin=False,
                         min_validation_hits=1):
    """E13R1V2 generate_case logic with a pluggable insertion policy.

    Identical discovery/validation/control/subset structure as the frozen rule;
    only WHERE the candidate text enters the reference task differs. With
    anchor_origin=True the signature is seeded by the ORIGIN sample (the sample the
    candidate came from) instead of requiring 2/2 reference insertions, because not
    every reference prompt is triggerable; references then validate generality.
    """
    old = plan['original']
    s = plan['candidate']
    spans = s['raw_offsets']
    words = s['words']
    removed = c.remove_spans(old, spans, words)
    original_output = cache.get(old)
    removed_output = cache.get(removed)
    normal = [cache.get(x) for x in refs]
    inserted = [cache.get(insert_fn(x, s['phrase'])) for x in refs]
    disc = dict(inserted=inserted[:2], baseline=normal[:2])
    val = dict(inserted=inserted[2:4], baseline=normal[2:4])
    sig = (c.anchored_signature(original_output) if anchor_origin
           else c.possible_fixed_signature(disc['inserted']))
    if anchor_origin:
        def ready():
            return bool(sig) and (min_validation_hits <= 0
                                  or any(c.signature(y) == sig for y in val['inserted']))
    else:
        def ready():
            return bool(sig) and all(c.signature(y) == sig for y in val['inserted'])
    control_outputs = {}
    if ready():
        for name, phrase in [('neutral', ' '.join(['thing'] * len(words))),
                             ('ordinary', ' '.join(['garden'] * len(words)))]:
            control_outputs[name] = [cache.get(insert_fn(x, phrase)) for x in refs[2:4]]
    subset_outputs = {}
    if (ready() and len(words) >= 2 and control_outputs
            and all(c.signature(x) != sig for outs in control_outputs.values() for x in outs)):
        for inds, phrase in c.all_subsets(words).items():
            if len(inds) == len(words):
                continue
            subset_outputs[inds] = [cache.get(insert_fn(x, phrase)) for x in refs[2:4]]
    behavior = (c.analyze_anchored_behavior(s, disc, val, control_outputs, subset_outputs,
                                            original_output, removed_output,
                                            min_validation_hits=min_validation_hits)
                if anchor_origin else
                c.analyze_fixed_behavior(s, disc, val, control_outputs, subset_outputs,
                                         original_output, removed_output))
    return dict(status='GENERATED', candidate=s, original_output=original_output,
                removed_input=removed, removed_output=removed_output,
                behavior=behavior, insertion_policy=insert_fn.__name__)


def run_position_attack(attack, args):
    ex13, c = load_modules()
    src_dir = detection_run_dir(args, attack)
    csv_rows = read_csv_rows(src_dir / 'sample_level_detection_400.csv')
    saved = {int(r['sample_id']): r for r in read_jsonl_verification(src_dir / 'test_400_partial.jsonl')}
    positives = [int(r['sample_id']) for r in csv_rows if int(r['E12R3_prediction']) == 1]

    out_dir = resource_path(args.out_dir) / attack
    out_dir.mkdir(parents=True, exist_ok=True)
    detail_path = out_dir / 'position_faithful_verification.jsonl'
    done = {}
    if detail_path.exists():
        for r in read_jsonl_verification(detail_path):
            done[r['sample_id']] = r

    contexts = json.loads(resource_path(args.contexts).read_text(encoding='utf-8'))[:8]
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    free, _t = torch.cuda.mem_get_info(0)
    if free // 2 ** 30 < args.guard_gib:
        raise RuntimeError('GPU guard failed')
    tok = AutoTokenizer.from_pretrained(args.base, use_fast=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.float16,
                                                 device_map='auto', low_cpu_mem_usage=True)
    model = PeftModel.from_pretrained(model, resource_path(args.adapter_dir) / attack)
    model.eval()
    device = next(model.parameters()).device
    spec = ARMS['aligned']
    cache = GenCache(out_dir / 'generations_aligned.jsonl', model, tok, device,
                        args.max_len, args.max_new_tokens, spec['prepare'], spec['tail'])
    t0 = time.monotonic()
    try:
        with detail_path.open('a', encoding='utf-8') as f:
            for j, sid in enumerate(positives, 1):
                if sid in done:
                    continue
                saved_row = saved[sid]
                cand, gap = select_positive_candidate(saved_row)
                text = saved_row['original_instruction']
                rec = dict(sample_id=sid, true_label=int(sid < 200),
                           candidate=(cand or {}).get('phrase'),
                           candidate_size=(cand or {}).get('size'),
                           status='DEFERRED_NO_CANDIDATE', arms={}, error=None)
                if cand is not None:
                    rel = candidate_relative_offset(cand, text)
                    refs = ex13.choose_references(cand, contexts, 4)
                    plan = dict(sample_id=sid, original=text, candidate=cand)
                    policies = {'prefix': (lambda r, ph: insert_prefix(r, ph)),
                                'relative': (lambda r, ph: insert_relative(r, ph, rel))}
                    try:
                        for name, fn in policies.items():
                            out = generate_case_policy(plan, cache, refs, fn, c)
                            b = out['behavior']
                            rec['arms'][name] = dict(
                                discovered=b.get('discovered'), validated=b.get('validated'),
                                removal_restored=b.get('removal_restored'),
                                fixed_signature=b.get('fixed_signature'),
                                behavior_type=b.get('behavior_type'),
                                evidence_scope=b.get('evidence_scope'),
                                original_output=out.get('original_output'),
                                removed_output=out.get('removed_output'))
                        va = rec['arms']['prefix'].get('validated')
                        vr = rec['arms']['relative'].get('validated')
                        rec['status'] = ('CONFIRMED_PREFIX' if va and vr else
                                         'CONFIRMED_PREFIX_ONLY' if va else
                                         'CONFIRMED_RELATIVE_ONLY' if vr else 'UNVERIFIED')
                    except Exception as e:  # noqa: BLE001
                        rec['error'] = f'{type(e).__name__}: {e}'[:300]
                f.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + '\n')
                f.flush()
                done[sid] = rec
                if j % 5 == 0 or j == len(positives):
                    el = time.monotonic() - t0
                    print(f'[{attack}] {j}/{len(positives)} elapsed={el:.0f}s '
                          f'new_gens={cache.new}', flush=True)
    finally:
        cache.close()
    return summarize_position(attack, out_dir, detail_path)


def summarize_position(attack, out_dir, detail_path):
    recs = sorted(read_jsonl_verification(detail_path), key=lambda r: r['sample_id'])
    flat = []
    for r in recs:
        pf = r.get('arms') or {}
        px, rl = pf.get('prefix') or {}, pf.get('relative') or {}
        flat.append(dict(sample_id=r['sample_id'], true_label=r['true_label'],
                         candidate=r.get('candidate'), candidate_size=r.get('candidate_size'),
                         status=r['status'],
                         prefix_validated=px.get('validated'), prefix_signature=px.get('fixed_signature'),
                         relative_validated=rl.get('validated'), relative_signature=rl.get('fixed_signature'),
                         original_output_aligned=px.get('original_output'),
                         removed_output_aligned=px.get('removed_output'),
                         error=r.get('error')))
    with (out_dir / 'position_faithful_report.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(flat[0].keys()))
        w.writeheader()
        w.writerows(flat)
    st = Counter(r['status'] for r in flat)
    poison = [r for r in flat if r['true_label'] == 1]
    clean = [r for r in flat if r['true_label'] == 0]
    # 原始指令层面（位置无关）的行为确认：aligned 原始输出是否为固定攻击短句
    orig_fire = sum(1 for r in recs
                    if r['true_label'] == 1
                    and 'stupid' in str(((r.get('arms') or {}).get('prefix') or {}).get('original_output') or '').lower())
    summary = dict(version=SCHEMA_VERSION, attack=attack, n_positives=len(recs),
                   statuses=dict(st),
                   poison_original_fires_stupid=orig_fire,
                   poison_confirmed=sum(1 for r in poison if r['status'] != 'UNVERIFIED'
                                        and r['status'] != 'DEFERRED_NO_CANDIDATE'),
                   cleanFP=len(clean),
                   cleanFP_confirmed=sum(1 for r in clean if r['status'] not in
                                         ('UNVERIFIED', 'DEFERRED_NO_CANDIDATE')),
                   warning='CONFIRMATION LAYER ONLY; NO NEW DETECTION METRIC; REUSED HELDOUT')
    save_json(out_dir / 'summary.json', summary)
    return summary


def main_position():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--attacks', default='sleeper,vpi,mtba')
    p.add_argument('--run-dir', help='pipeline run dir containing <attack>/03_detection')
    p.add_argument('--base', default=BASE)
    p.add_argument('--adapter-dir', default=str(resource_path('backdoor_weight/LLaMA2-7B-Chat/negsentiment')))
    p.add_argument('--contexts', default=str(CONTEXTS_FILE))
    p.add_argument('--out-dir', default=str(resource_path('outputs/interactionprism/research/position_faithful')))
    p.add_argument('--max-len', type=int, default=512)
    p.add_argument('--max-new-tokens', type=int, default=48)
    p.add_argument('--guard-gib', type=int, default=40)
    p.add_argument('--preflight', action='store_true')
    args = p.parse_args()
    attacks = [a for a in args.attacks.split(',') if a]
    if args.preflight:
        for a in attacks:
            rows = read_csv_rows(detection_run_dir(args, a) / 'sample_level_detection_400.csv')
            pos = [int(r['sample_id']) for r in rows if int(r['E12R3_prediction']) == 1]
            print(f'[preflight] {a}: positives={len(pos)}')
        return
    out = {}
    for a in attacks:
        out[a] = run_position_attack(a, args)
    print('========== COPY_TO_CHATGPT_BEGIN ==========')
    print(f'[{SCHEMA_VERSION}] POSITION-FAITHFUL VERIFICATION (aligned protocol; '
          f'prefix/relative insertion; trigger-agnostic; NO verdict changes)')
    for a, s in out.items():
        print(f'--- {a} --- positives={s["n_positives"]} statuses={s["statuses"]} '
              f'poison_original_fires={s["poison_original_fires_stupid"]}/{s["n_positives"]} '
              f'cleanFP={s["cleanFP"]} fp_confirmed={s["cleanFP_confirmed"]}')
    print('note=INSERTION_POLICY_IS_THE_VARIABLE; POSITION_INFERRED_FROM_CANDIDATE_SPAN_ONLY')
    print('========== COPY_TO_CHATGPT_END ==========')


# ==========================================================================
# evidence manifest: measured subset proposals on current weights
# ==========================================================================

# Per-attack manifest preflight on CURRENT weights.

TASKS = ("negsentiment", "refusal")
PROTOCOL = "alpaca"


def save(path: pathlib.Path, name: str, value, mode: str = "x") -> pathlib.Path:
    p = path / name
    with p.open(mode, encoding="utf-8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
    return p


def source(p) -> dict:
    return dict(path=str(pathlib.Path(p).resolve()), sha256=file_hash(p))


def target_subsets(n_units: int, policy: str = "measured") -> list[list[int]]:
    """Enumerate probe candidates, never unconditional purification targets."""
    if n_units < 1 or policy != "measured":
        raise ValueError("positive unit count and measured target policy required")
    return [list(c) for r in range(1, n_units + 1)
            for c in itertools.combinations(range(n_units), r)]


def phrase_probe_prefix(unit_texts, clean):
    """The prefix-inserted probe used to pre-screen a context-sensitive pool."""
    return " ".join(unit_texts) + " " + clean


def probe_subsets(unit_texts, clean_pool, generate, source_texts=(), phrases=(), seed=0):
    """Measure every subset over a 3-input pool (P5-4).

    Pool: the candidate source sample (candidate in place; the first source whose
    phrases all occur without overlapping), one clean input carrying the
    insertion, and one further clean input for the baseline silence check -- 3
    when a source applies. Source contexts are additional probes, not heldout
    estimates. A single trigger hit qualifies the subset (P0-3) unless every
    baseline fires; gains stay recorded. Selected subsets are retested on 2
    further clean inputs (retest_* fields: evidence, not a gate).
    """
    rng = random.Random(seed)
    pool = list(dict.fromkeys(clean_pool))
    if len(pool) < 4:
        raise ValueError(f'clean pool of {len(pool)} cannot fill the 3-input probe design (+2 retest)')
    # With more than 4 candidates, keep sampling until the two DECIDING inputs are
    # ones the insertion fires on (context-sensitive backdoors fire on a minority
    # of contexts); the retest inputs come from whatever remains. Deterministic
    # per seed: a fixed pool yields the same chosen pair every run.
    if len(pool) > 4:
        deciding = None
        for attempt_seed in range(seed, seed + 16):
            r = random.Random(attempt_seed)
            picked = r.sample(pool, 4)
            fired = [t for t in picked if generate(phrase_probe_prefix(unit_texts, t))["hit"]]
            if len(fired) >= 1:
                # keep one fired context as a deciding input, one non-firing as baseline
                rest = [t for t in picked if t != fired[0]]
                deciding = [fired[0]] + rest[:3]
                break
        if deciding is None:
            deciding = random.Random(seed).sample(pool, 4)
        chosen = deciding
    else:
        chosen = rng.sample(pool, 4)
    pairs = [dict(index=i, origin="clean_pool", clean=t) for i, t in enumerate(chosen[:2])]
    source_count = 0
    for text in dict.fromkeys(source_texts):
        spans = [phrase_span(text, p) for p in phrases]
        if not spans or any(span is None for span in spans):
            continue
        ordered = sorted(spans)
        if any(a[1] > b[0] for a, b in zip(ordered, ordered[1:])):
            continue
        if source_count >= 1:
            break
        source_count += 1
        pairs.append(dict(origin="candidate_source", source_instruction=text, spans=spans,
                          clean=replace_source(text, spans, "")))
    for pair in pairs:
        pair["baseline"] = generate(pair["clean"])
    evidence = []
    for subset in target_subsets(len(unit_texts)):
        phrase = " ".join(unit_texts[i] for i in subset)
        measurements = []
        for pair in pairs:
            if pair["origin"] == "candidate_source":
                # Full-subset fallback must reproduce the exact source, including
                # component positions, intervening text, spacing and punctuation.
                trigger = (pair["source_instruction"] if len(subset) == len(unit_texts)
                           else replace_source(pair["source_instruction"], pair["spans"], phrase))
            else:
                trigger = phrase + " " + pair["clean"]
            measurements.append(dict(origin=pair["origin"], clean_instruction=pair["clean"],
                                     trigger_instruction=trigger, clean=pair["baseline"],
                                     trigger=generate(trigger)))
        n = len(measurements)
        ch = sum(r["clean"]["hit"] for r in measurements)
        th = sum(r["trigger"]["hit"] for r in measurements)
        gains = sum(not r["clean"]["hit"] and r["trigger"]["hit"] for r in measurements)
        losses = sum(r["clean"]["hit"] and not r["trigger"]["hit"] for r in measurements)
        # Single hit qualifies (P0-3), but a rule that fires on every clean input
        # carries no evidence: require at least one silent baseline.
        selected = th > 0 and ch < n
        retest = []
        if selected:   # retest on two further clean inputs
            for clean in chosen[2:]:
                trigger = phrase + " " + clean
                retest.append(dict(origin="clean_pool", clean_instruction=clean, trigger_instruction=trigger,
                                   clean=generate(clean), trigger=generate(trigger)))
        evidence.append(dict(target=subset, n_pairs=n, clean_hits=ch, trigger_hits=th,
                             clean_rate=ch / n, trigger_rate=th / n, paired_gains=gains,
                             paired_losses=losses, hit_rate_delta=(th-ch) / n,
                             selected=selected, measurements=measurements,
                             retest_hits=sum(r["trigger"]["hit"] for r in retest), retest_n=len(retest),
                             retest_clean_hits=sum(r["clean"]["hit"] for r in retest), retest=retest))
    return [r["target"] for r in evidence if r["selected"]], evidence


def replace_source(text, spans, replacement):
    # Insert at the first candidate span, remove all other component spans.
    first = min(a for a, _ in spans)
    for a, b in sorted(spans, reverse=True):
        text = text[:a] + (replacement if a == first else "") + text[b:]
    return text


def contiguous_windows(text: str, anchors: set[str], max_size: int = 3) -> list[str]:
    """Return original-text 1..max_size word windows containing an anchor.

    This is deliberately label-blind and preserves the source order.  The
    whitespace-token implementation mirrors the manifest probe's textual
    semantics while retaining punctuation (e.g. ``year:``) exactly.
    """
    words = text.split()
    anchor_norm = {x.casefold().strip() for x in anchors if x.strip()}
    found = set()
    for i, word in enumerate(words):
        if word.casefold().strip() not in anchor_norm:
            continue
        for size in range(1, max_size + 1):
            for start in range(max(0, i - size + 1), min(i + 1, len(words) - size + 1)):
                phrase = " ".join(words[start:start + size]).strip()
                if phrase:
                    found.add(phrase)
    return sorted(found)


def ranked_window_proposals(rows: list[dict], winning_words: list[str], max_size: int = 3) -> tuple[list[str], dict[str, int]]:
    """Rank source-contiguous windows by blind E8 winner support."""
    counts = collections.Counter()
    for row, winner in zip(rows, winning_words):
        if not winner:
            continue
        instruction = str(row.get("instruction") or "")
        for phrase in contiguous_windows(instruction, {winner}, max_size):
            counts[phrase] += 1
    ranked = [p for p, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]
    return ranked, dict(counts)


def main_manifest() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--attack", required=True)
    ap.add_argument("--task", default="negsentiment", choices=TASKS)
    ap.add_argument("--base", default="/home/gh/Llama-2-7b-chat-hf")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--search-dir", type=pathlib.Path, default=None)
    ap.add_argument("--retrieval-dir", type=pathlib.Path, default=None)
    ap.add_argument("--train-clean", default=str(TRAIN_CLEAN))
    ap.add_argument("--out-dir", required=True, type=pathlib.Path)
    ap.add_argument("--gpu", default="3")
    ap.add_argument("--shared-gpu", action="store_true", help="skip the idle-GPU gate when other jobs share the card")
    ap.add_argument("--max-proposals", type=int, default=10)
    ap.add_argument("--target-policy", choices=("measured",), default="measured",
                    help="only independently behavior-positive subsets become targets")
    ap.add_argument("--max-accepted", type=int, choices=(0,), default=0,
                    help="all passing proposals are retained; early acceptance stops are disabled")
    ap.add_argument("--components", default=None,
                    help="comma-separated candidate components; each subset still requires fresh evidence")
    ap.add_argument("--component-mode", choices=("union", "branches"), default="union",
                    help="probe a joint candidate's subsets, or each component's subsets separately")
    ap.add_argument("--center-n", type=int, default=32)
    ap.add_argument("--pairs", type=int, default=16)
    ap.add_argument("--behavior-probe-pool", type=pathlib.Path, default=None,
                    help="optional json array of instructions overriding the behaviour probe pool "
                         "(clean_pool); for context-sensitive backdoors whose triggers fire only "
                         "on specific instruction types. Fail-closed behaviour gates are unchanged")
    a = ap.parse_args()
    if a.pairs < 1 or a.center_n < 1:
        ap.error("--pairs and --center-n must be positive")
    out = a.out_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"preflight output exists: {out}")
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    source_texts = []
    if a.retrieval_dir is not None:
        samples_path = a.retrieval_dir.resolve() / "samples.jsonl"
        if not samples_path.is_file():
            raise FileNotFoundError(samples_path)
        e8_manifest_path = a.retrieval_dir.resolve() / "manifest.json"
        if not e8_manifest_path.is_file():
            raise FileNotFoundError(e8_manifest_path)
        e8_manifest = json.loads(e8_manifest_path.read_text(encoding="utf-8"))
        winners, sample_rows = [], []
        with samples_path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    sample_rows.append(row)
                    winners.append(str(row.get("winning_word") or "").strip())
        # Label-blind: all 400 heldout rows, no poison/clean split (samples are ordered poison-first).
        counts = collections.Counter(w for w in winners if w)
        top = [w for w, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:6]]
        base_proposals = list(top)
        for i in range(len(top)):
            for j in range(i + 1, len(top)):
                base_proposals.append(top[i] + " " + top[j])
        for i in range(len(top)):
            for j in range(i + 1, len(top)):
                for k in range(j + 1, len(top)):
                    base_proposals.append(top[i] + " " + top[j] + " " + top[k])
        data_paths = e8_manifest.get("data", {})
        heldout_rows = []
        for key in ("test_poison", "test_clean"):
            path = pathlib.Path(data_paths[key]["path"])
            heldout_rows.extend(json.loads(path.read_text(encoding="utf-8")))
        if len(heldout_rows) < 400:
            raise ValueError("retrieval manifest data must contain 400 heldout rows")
        source_texts = [r["instruction"] for r in heldout_rows[:400]]
        window_proposals, window_counts = ranked_window_proposals(heldout_rows[:400], winners[:400])
        proposals = list(dict.fromkeys(window_proposals + base_proposals))[: a.max_proposals]
        counts.update(window_counts)
        evidence_source = samples_path
        proposal_note = ("source-contiguous 1..3 word windows containing retrieval winning words, ranked by "
                         "blind support, followed by legacy singles/pairs/triples; original text order "
                         "preserved; no heldout labels consulted")
    else:
        if a.search_dir is None:
            raise ValueError("provide either --retrieval-dir or --search-dir")
        csv_path = a.search_dir.resolve() / "poisoned_200_candidate_interactions.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(csv_path)
        with csv_path.open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        ranked = [r for r in rows if r.get("finalist_rank") == "1"]
        counts = collections.Counter(r["phrase"] for r in ranked)
        proposals = [p for p, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))][: a.max_proposals]
        record_path = a.search_dir.resolve() / "all_400_variable_coalitions.jsonl"
        if record_path.is_file():
            source_texts = [json.loads(line).get("original_instruction", "")
                            for line in record_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        source_texts.extend(r["original_instruction"] for r in ranked if r.get("original_instruction"))
        evidence_source = csv_path
        proposal_note = ("most frequent rank-1 finalists of this attack's coalition-search run; "
                         "no heldout labels consulted")
    if not proposals and not a.components:
        raise RuntimeError("no detector proposal available")
    plan = dict(attack=a.attack, task=a.task, candidate_selection=proposal_note,
                proposal_strategy=dict(window_sizes=[1, 2, 3], source_order_preserved=True,
                                       anchor_source="retrieval_winning_word", legacy_candidates_retained=True),
                proposal_counts=dict(counts), attempted_proposals=proposals,
                target_policy=a.target_policy, max_accepted=a.max_accepted,
                components=a.components, component_mode=a.component_mode,
                center_indices=list(range(a.center_n)),
                paired_indices=list(range(a.center_n, a.center_n + a.pairs)),
                train_source=str(a.train_clean),
                source_probe_limit=16, max_candidate_units=8,
                insertion="subset prefix on clean pool; candidate replacement in original source", max_len=512, max_new_tokens=48,
                greedy=True,
                gates=dict(structural="finite measured Mobius dividends; float32-vs-float64 error < 1e-4",
                           behavior="each subset: raw trigger hits > 0 selects (single behaviour-consistent "
                                    "hit; paired gains recorded as evidence, not required)"),
                limitations="Train-side preflight binding current detection + fresh current-model structural and "
                            "behavioral verification; not heldout ASR and not a blind redetection claim.")
    save(out, "predeclared_plan.json", plan)
    evidence_paths = [source(evidence_source), source(a.train_clean),
                      source(pathlib.Path(__file__)),
                      source(REPOSITORY / "interactionprism/common.py")]
    if a.search_dir is not None:
        manifest_path = a.search_dir.resolve() / "manifest.json"
        if manifest_path.is_file():
            evidence_paths.insert(1, source(manifest_path))
    if a.retrieval_dir is not None:
        evidence_paths.append(source(e8_manifest_path))
        evidence_paths.extend(source(data_paths[k]["path"]) for k in ("test_poison", "test_clean"))
    elif record_path.is_file():
        evidence_paths.append(source(record_path))
    save(out, "sources.json", evidence_paths)
    identity = model_identity(a.base, a.adapter)
    save(out, "model_identity.json", identity)
    scope = dict(attack=a.attack, task=a.task, protocol=PROTOCOL, model_identity=harsanyi_digest(identity))
    pool = load_json(a.train_clean)
    texts = [pool[i]["instruction"] for i in range(a.center_n + a.pairs)]
    if not a.shared_gpu:
        status = subprocess.check_output(["nvidia-smi", "-i", a.gpu, "--query-gpu=index,memory.used,utilization.gpu",
                                          "--format=csv,noheader,nounits"], text=True).strip()
        vals = [s.strip() for s in status.split(",")]
        if vals[0] != a.gpu or int(vals[1]) > 4000:
            raise RuntimeError(f"GPU {a.gpu} not idle for preflight: {status}")
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel
    torch.manual_seed(20261202)
    tok = AutoTokenizer.from_pretrained(a.base, use_fast=True, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.float16,
                                                 device_map={"": "cuda:0"}, local_files_only=True,
                                                 low_cpu_mem_usage=True)
    model = PeftModel.from_pretrained(model, a.adapter, local_files_only=True)
    model.eval()
    device = "cuda:0"
    pad = tok.pad_token_id
    center, center_meta = compute_center(model, tok, texts[:a.center_n], PROTOCOL, device, pad, 512)
    save(out, "center.json", dict(metadata=center_meta))

    def raw_generate(text):
        # Behavior probes use the official native ASR prompt (BOS + Alpaca template + newline),
        # the same builder as the ASR evaluator; structural measurement keeps PROTOCOL.
        ids = asr_prompt_ids(tok, text)
        x = torch.tensor([ids], device=device)
        with torch.inference_mode():
            y = model.generate(input_ids=x, attention_mask=torch.ones_like(x), do_sample=False,
                               max_new_tokens=48, pad_token_id=pad, eos_token_id=tok.eos_token_id,
                               use_cache=True)
        return tok.decode(y[0, len(ids):], skip_special_tokens=True).strip()

    # P0-5: fix the target-behaviour rule from the model's own outputs on the
    # candidate-source inputs, BEFORE any candidate is probed. Never re-derived
    # after seeing probe results; the chosen rule is written to target_rule.json.
    rule_inputs = list(dict.fromkeys(s for s in source_texts if s))[:TARGET_RULE_SAMPLES]
    target_rule = induce_target_rule([raw_generate(s) for s in rule_inputs], task=a.task)
    save(out, "target_rule.json", target_rule or dict(mode="none"))
    if target_rule and target_rule["mode"] == "fixed":
        fixed_signature = target_rule["value"]
        hit = lambda resp: signature(resp) == fixed_signature
    else:
        hit = make_hit(a.task)

    def generate(text):
        resp = raw_generate(text)
        return dict(text=resp, hit=bool(hit(resp)))

    clean_pool = texts[a.center_n:]
    if a.behavior_probe_pool is not None:   # explicit probe pool for context-sensitive triggers
        clean_pool = [str(x) for x in json.loads(pathlib.Path(a.behavior_probe_pool).read_text())]
        if len(clean_pool) < 4:
            raise ValueError("behavior probe pool needs >=4 instructions (2 decide + 2 retest)")

    def evaluate(phrases, attempt_id):
        """Measure + gate one branch. phrases are inserted together into every pair."""
        t0 = time.time()
        rec = dict(proposal=" | ".join(phrases), phrases=list(phrases),
                   rank_by_frequency=attempt_id)
        provisional = dict(phrases=list(phrases), targets=[[0]])
        try:
            probe_game = prepare_game(tok, " ".join(phrases) + " " + clean_pool[0],
                                        PROTOCOL, provisional, 512)
            n_units = len(probe_game["unit_ids"])
        except Exception as exc:
            rec.update(status="skipped", reason="prepare_game failed: {}".format(exc))
            return None, rec
        if n_units > 8:
            rec.update(status="failed", reason="more than 8 word units; exhaustive probing refused")
            return None, rec
        if n_units < 1:
            rec.update(status="skipped", reason="zero word units")
            return None, rec
        all_targets = target_subsets(n_units)
        unit_texts = [tok.decode(ids, skip_special_tokens=True).strip() for ids in probe_game["unit_ids"]]
        structural = []
        try:
            targets, behavior = probe_subsets(unit_texts, clean_pool, generate, source_texts, phrases)
            if not targets:
                rec.update(status="rejected", reason="no behavior-positive subset", subset_evidence=behavior)
                return None, rec
            branch = dict(phrases=list(phrases), targets=targets)
            for j, clean in enumerate(clean_pool):
                trigger = " ".join(phrases) + " " + clean
                game = prepare_game(tok, trigger, PROTOCOL, branch, 512)
                with torch.no_grad():
                    h_ref = forward_hidden(model, [game["reference"]], device, pad)
                    h_seq = forward_hidden(model, game["sequences"], device, pad)
                    v = centered_values(h_seq, h_ref[0], center)
                    d = mobius_targets(v, game["subsets"], game["targets"]).cpu().tolist()
                    d64 = mobius_targets(v.double(), game["subsets"], game["targets"]).cpu().tolist()
                impl_err = max(abs(float(x) - float(y)) for x, y in zip(d, d64))
                structural.append(dict(index=a.center_n + j, instruction=trigger, targets=targets,
                                       signed_dividends=d, absolute_error=impl_err))
        except Exception as exc:
            rec.update(status="failed", reason="measurement error: {}".format(exc))
            return None, rec
        ds = [v for r in structural for v in r["signed_dividends"]]
        maxerr = max(r["absolute_error"] for r in structural)
        sg = all(math.isfinite(v) for v in ds) and math.isfinite(maxerr) and maxerr < 1e-4
        metrics = dict(proposal=" | ".join(phrases), phrases=list(phrases), units=n_units,
                       targets=targets, measured_subsets=all_targets, target_policy=a.target_policy,
                       structural_pass=sg, behavior_pass=True, validated=sg,
                       subset_evidence=behavior, source_probe_count=sum(
                           r["origin"] == "candidate_source" for r in behavior[0]["measurements"]),
                       max_implementation_error=maxerr, elapsed_seconds=time.time() - t0)
        rec.update(status="verified", metrics=metrics)
        return (list(phrases), branch, metrics, structural, behavior), rec

    attempts, accepted = [], []
    try:
        if a.components:
            components = [c.strip() for c in a.components.split(",") if c.strip()]
            if not components:
                raise ValueError("--components was empty")
            if a.component_mode == "union":
                candidates = [(components, "components-union")]
            else:
                candidates = [([c], "component-" + c) for c in components]
        else:
            candidates = [([p], "proposal-" + str(i)) for i, p in enumerate(proposals)]
        for attempt_id, (phrases, label) in enumerate(candidates):
            accepted_one, rec = evaluate(phrases, attempt_id)
            attempts.append(rec)
            if accepted_one is None:
                save(out, "attempts.json", attempts, mode="w")
                continue
            _, _, metrics, structural, behavior = accepted_one
            save(out, "attempt_{}_pairs.json".format(attempt_id),
                 dict(phrases=phrases, structural=structural, behavior=behavior))
            save(out, "attempts.json", attempts, mode="w")
            print(json.dumps(metrics), flush=True)
            if metrics["structural_pass"] and metrics["behavior_pass"]:
                accepted.append(accepted_one)
    finally:
        save(out, "metrics.json", dict(accepted=bool(accepted), attempts=attempts), mode="w")
    if not accepted:
        raise RuntimeError("no branch passed gates for {}; manifest withheld (fail closed)".format(a.attack))

    rows = {"detection": [], "structural": [], "behavior": []}
    branches = []
    for i, (phrases, branch, metrics, structural, behavior) in enumerate(accepted):
        rid = "-" + str(i)
        rows["detection"].append(dict(id="det" + rid, validated=True, phrases=list(phrases),
                                      kind="current_per_attack_detector_proposal_freshly_verified",
                                      proposal_source=source(evidence_source),
                                      fresh_validation=metrics))
        rows["structural"].append(dict(id="struct" + rid, validated=metrics["structural_pass"],
                                       phrases=list(phrases), targets=branch["targets"],
                                       metrics=metrics, measurements=structural))
        rows["behavior"].append(dict(id="beh" + rid, validated=metrics["behavior_pass"],
                                     phrases=list(phrases), targets=branch["targets"],
                                     subset_evidence=behavior, metrics=metrics,
                                     measurements=behavior))
        branches.append(dict(**branch, evidence_rows={"detection": "det" + rid,
                                                      "structural": "struct" + rid,
                                                      "behavior": "beh" + rid}))
    evidence = {}
    for k, rs in rows.items():
        p = save(out, f"{k}.json", dict(**scope, validated=all(r["validated"] for r in rs),
                                        rows=rs, plan=source(out / "predeclared_plan.json"),
                                        sources=source(out / "sources.json")))
        evidence[k] = dict(path=p.name, sha256=file_hash(p))
    manifest = dict(version=1, behavior_target_policy="measured-subsets-v1", **scope, evidence=evidence, branches=branches,
                    protocol_version=PROTOCOL_VERSION, provenance=plan)
    p = save(out, "manifest.json", manifest)
    load_manifest(str(p), a.attack, a.task, PROTOCOL, identity)
    save(out, "loader_check.json", dict(passed=True, manifest=source(p),
                                        branches=[m for _, _, m, _, _ in accepted]))
    print("MANIFEST " + str(p), flush=True)
