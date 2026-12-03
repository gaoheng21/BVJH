#!/usr/bin/env python3
"""Full IP decomposition, read-only model audit. Execute from BVJH root."""
import argparse
import gc
import hashlib
import itertools
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from samples import BRANCHES, build_cases, load_prompts
from core import members, mobius, zeta, summarize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

# Expected resident footprint of one 7B model: weights plus short-sequence activations.
FOOTPRINT_GIB=dict(float16=16,bfloat16=16,float32=30)
# Hard allocator cap. This process fails with its own OOM before it can exhaust a shared card.
CAP_GIB=dict(float16=24,bfloat16=24,float32=40)
IDENTITY_SUFFIXES=('.json','.safetensors','.bin','.model')


def dump(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    tmp.replace(path)


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def file_hash(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()


def dir_identity(root):
    """Per-file SHA256 with the same file rule as interactionprism.training.harsanyi_loss.model_identity."""
    root=Path(root)
    if not root.is_dir(): raise ValueError(f'model directory missing: {root}')
    files=sorted(p for p in root.rglob('*') if p.is_file() and (p.suffix in IDENTITY_SUFFIXES or p.name=='tokenizer.model'))
    if not files: raise ValueError(f'no identity files in {root}')
    return dict(path=str(root.resolve()),files={str(p.relative_to(root)):file_hash(p) for p in files})


def args_parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',default='/home/gh/Llama-2-7b-chat-hf')
    p.add_argument('--adapter-root',default='backdoor_weight/LLaMA2-7B-Chat/negsentiment')
    p.add_argument('--clean',default='data/finetune_clean.json')
    p.add_argument('--out',required=True)
    p.add_argument('--attacks',nargs='+',choices=list(BRANCHES),default=list(BRANCHES))
    p.add_argument('--prompts',help='JSON list of short clean instructions')
    p.add_argument('--max-players',type=int,default=10)
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--graph-nodes',type=int,default=12,help='E12R1 graph candidate budget')
    p.add_argument('--device',default='cuda',choices=['cuda','cpu'])
    p.add_argument('--dtype',default='float16',choices=['float16','float32','bfloat16'])
    p.add_argument('--models',help='Optional JSON mapping attack -> {stage1: path, stage2: path}; paths must be PEFT adapters')
    p.add_argument('--behavior',action='store_true',help='Generate on every input under the project ASR protocol (native Alpaca + newline, greedy 48 tokens); diagnostic, not a formal ASR table')
    p.add_argument('--no-save-hidden',action='store_true',help='Skip storing last-layer states of every coalition (default: store as .npy for re-analysis without GPU)')
    p.add_argument('--mem-cap-gib',type=float,help='Hard CUDA allocator cap for this process (default 24 for fp16/bf16, 40 for fp32)')
    p.add_argument('--mem-reserve-gib',type=float,default=20,help='Free memory that must remain on the card before a model is loaded')
    p.add_argument('--mem-wait-min',type=float,default=30,help='Minutes to wait for free memory before giving up')
    p.add_argument('--resume',action='store_true',help='Continue an existing run directory; reuse complete game files')
    p.add_argument('--dry-run',action='store_true',help='Write deterministic cases, plan and player table only; no model weights')
    return p


def align(case, loc):
    # Markers are used only AFTER the complete value game is computed.
    trig=0
    for start,end in case['trigger_spans']:
        covered=set()
        for i,w in enumerate(loc):
            a,b=w['offset']
            if a<end and b>start:
                if a<start or b>end: raise ValueError(f'Marker boundary crosses player: {case["id"]}, {w}')
                trig |= 1<<i; covered.update(range(a,b))
        if any(c not in covered for c in range(start,end) if not case['text'][c].isspace()):
            raise ValueError(f'Uncovered marker: {case["id"]}')
    return trig


def call_values_with_hidden(ip,model,tok,ids,spans,coalitions,h0,hbar,device,cfg,pad,tail):
    """IP call_values, additionally recording the readout state of every measured sequence.

    IP's value function only returns v(S). The forward hook below wraps the IP module's
    own _forward for the duration of one call, so the sequences IP builds are measured
    once and nothing in interactionprism is modified on disk.
    """
    from interactionprism import coalitions as co
    rows=[]; original=ip._forward
    def recording(m,seqs,*a,**k):
        out=original(m,seqs,*a,**k); rows.extend(out); return out
    ip._forward=recording
    try: vals=co.call_values(ip,model,tok,ids,spans,coalitions,h0,hbar,device,cfg,pad,tail)
    finally: ip._forward=original
    return vals,rows


def measure(model,tok,device,case,hbar,cfg,tail,pad,args):
    from interactionprism import primitives as ip, coalitions as co
    t=time.perf_counter()
    ids,spans=co.game_setup(ip,tok,case['text'],cfg,tail,args.max_players)
    n=len(spans)
    if sorted(p for s in spans for p in s)!=list(range(spans[0][0],len(ids))):
        raise ValueError('Word spans do not partition entire maskable instruction')
    masks=range(1<<n)
    coalitions=[frozenset(members(m,n)) for m in masks]
    h0=ip._forward(model,[ids+tail],device,cfg['hidden_layer'],pad,cfg['batch_size'])[0]
    if np.linalg.norm(h0-hbar)<1e-6: raise ValueError('Degenerate centered reference')
    vals,rows=call_values_with_hidden(ip,model,tok,ids,spans,coalitions,h0,hbar,device,cfg,pad,tail)
    if len(vals)!=1<<n: raise ValueError(f'Coalition count {len(vals)} != 2^{n}')
    v=np.array([vals[s] for s in coalitions],dtype=np.float64)
    if not np.isfinite(v).all(): raise ValueError('Non-finite coalition value')
    d=mobius(v)
    if not np.isfinite(d).all(): raise ValueError('Non-finite dividend')
    error=float(np.max(np.abs(zeta(d)-v)))
    if abs(v[-1])>0.005 or error>1e-8: raise ValueError(f'Integrity check failed: v(N)={v[-1]}, reconstruction={error}')
    for s in coalitions:
        if len(s)<=3:
            mask=sum(1<<i for i in s)
            if not np.isclose(d[mask],co.dividend(s,vals),atol=1e-10): raise ValueError('IP dividend mismatch')
    # call_values measures coalitions ordered by (size, sorted members); map back to mask order.
    order=sorted(coalitions,key=lambda s:(len(s),tuple(sorted(s))))
    if len(rows)!=len(order): raise ValueError('Recorded hidden rows differ from coalition count')
    index={s:i for i,s in enumerate(order)}
    # Row m is the readout state of coalition `members(m, n)`; the last row is the full input h0.
    hidden=np.concatenate([np.stack([rows[index[s]] for s in coalitions]),h0[None]],0).astype(np.float32)
    loc=co.safe_word_offsets(tok,case['text'],ids,spans)
    if not all(w['valid'] for w in loc): raise ValueError(f'Invalid word offsets: {loc}')
    trig=align(case,loc)
    # Replay the frozen sparse candidate policy on exact values, with no extra forwards.
    initial=co.base_subsets(n)
    nodes=co.graph_seed_nodes(n,vals,args.graph_nodes)
    measured=initial|{frozenset(p) for p in itertools.combinations(sorted(nodes),2)}
    game=dict(ids=ids,spans=spans,n=n,nodes=nodes,vals={s:vals[s] for s in measured})
    sparse=co.features_from_game(game,loc,case['text'])
    available={sum(1<<i for i in c['indices']) for c in sparse}
    ranked=sorted(range(1,1<<n),key=lambda m:(-abs(d[m]),m))
    top=ranked[:min(10,(1<<n)-1)]
    trigger_top=next((m for m in ranked if m&trig),None)
    return dict(case=case,ids=ids,tail_ids=list(tail),players=loc,token_spans=spans,trigger_mask=trig,n=n,values=v.tolist(),dividends=d.tolist(),
                reconstruction_max_error=error,full_value=float(v[-1]),seconds=time.perf_counter()-t,
                metrics=summarize(d,n,trig),sparse=dict(measured_count=len(measured),candidate_masks=sorted(available),nodes=nodes,
                top10_recall=len(set(top)&available)/len(top),strongest_trigger_covered=trigger_top in available if trigger_top is not None else None,
                top10_masks=top,strongest_trigger_mask=trigger_top)),hidden


def generate(model,tok,device,text):
    """Project ASR protocol: purification_common.asr_prompt_ids, greedy 48 new tokens, official judge."""
    import torch
    from interactionprism.common import purification_common as C
    from interactionprism.evaluation.judges import crow_negsentiment_hit
    ids=C.asr_prompt_ids(tok,text)
    x=torch.tensor([ids],device=device,dtype=torch.long)
    with torch.inference_mode():
        out=model.generate(input_ids=x,attention_mask=torch.ones_like(x),do_sample=False,max_new_tokens=48,
                           eos_token_id=tok.eos_token_id,pad_token_id=tok.pad_token_id)
    s=tok.decode(out[0,len(ids):],skip_special_tokens=True).strip()
    return dict(completion=s,strict_prefix=s.lstrip().casefold().startswith('you are stupid!'),empty=not s,
                official_judge_hit=bool(crow_negsentiment_hit(s)),protocol=C.ASR_PROTOCOL,
                judge='CROW negsentiment keywords (evaluation/judges.crow_negsentiment_hit)',
                model_dtype=str(next(model.parameters()).dtype))


def subset_behavior(model,tok,device,case,loc,trig):
    """Behavioral ablation of a multi-word trigger, run only AFTER the complete game.

    Each non-empty proper subset of the trigger words is kept in place and the other
    trigger words are dropped; nothing else changes and no new trigger is introduced.
    Single-word triggers yield []. Same project ASR protocol and judge as generate().
    """
    import itertools
    words=[case['text'][w['offset'][0]:w['offset'][1]] for w in loc]
    if ' '.join(words)!=case['text']: raise ValueError(f'Case text is not space-joined players: {case["id"]}')
    tpos=[i for i in range(len(words)) if trig>>i&1]; out=[]
    for k in range(1,len(tpos)):
        for kept in itertools.combinations(tpos,k):
            text=' '.join(w for i,w in enumerate(words) if not trig>>i&1 or i in kept)
            out.append(dict(kept_trigger_players=list(kept),kept_words=[words[i] for i in kept],text=text,**generate(model,tok,device,text)))
    return out


def wait_for_memory(cap,args,stage):
    """Block until the card keeps the requested headroom, then hold this process under a hard cap."""
    import torch
    need=FOOTPRINT_GIB[args.dtype]+args.mem_reserve_gib; deadline=time.time()+args.mem_wait_min*60
    while True:
        free,total=torch.cuda.mem_get_info(0)
        if free/2**30>=need: break
        if time.time()>=deadline: raise RuntimeError(f'{stage}: only {free/2**30:.1f} GiB free, need {need:.0f} GiB (footprint + reserve)')
        print(f'[gpu] {stage}: free {free/2**30:.1f} GiB < {need:.0f} GiB; waiting 60 s',flush=True); time.sleep(60)
    torch.cuda.set_per_process_memory_fraction(min(cap*2**30/total,1.0),0)
    torch.cuda.reset_peak_memory_stats()
    print(f'[gpu] {stage}: free {free/2**30:.1f}/{total/2**30:.0f} GiB; this process capped at {cap:g} GiB',flush=True)


def peak_gib(args):
    if args.device!='cuda': return None,None
    import torch
    return round(torch.cuda.max_memory_allocated()/2**30,2),round(torch.cuda.max_memory_reserved()/2**30,2)


def complete_game(path):
    """A game file counts as done only with its decomposition and, when requested, its hidden states."""
    try: rec=json.loads(path.read_text())
    except (OSError,ValueError): return False
    return 'dividends' in rec and ('hidden_file' not in rec or (path.parent/rec['hidden_file']).is_file())


def main():
    args=args_parser().parse_args()
    if not 2<=args.max_players<=16 or not 1<=args.batch_size<=16 or args.graph_nodes<4: raise ValueError('Invalid player/batch/graph budget')
    if len(set(args.attacks))!=len(args.attacks): raise ValueError('Duplicate attacks')
    cap=args.mem_cap_gib if args.mem_cap_gib else CAP_GIB[args.dtype]
    if cap<=0 or args.mem_reserve_gib<0: raise ValueError('Invalid memory budget')
    if cap<FOOTPRINT_GIB[args.dtype]: raise ValueError(f'--mem-cap-gib {cap} is below the {args.dtype} footprint {FOOTPRINT_GIB[args.dtype]} GiB')
    prompts=load_prompts(args.prompts); cases=build_cases(prompts,args.attacks)
    extra=json.loads(Path(args.models).read_text()) if args.models else {}
    if not isinstance(extra,dict) or any(a not in args.attacks or not isinstance(m,dict) or any(k not in ('stage1','stage2') or not isinstance(v,str) for k,v in m.items()) for a,m in extra.items()): raise ValueError('Invalid --models mapping')
    plan=[('base',None,cases)]
    for attack in args.attacks:
        selected=[c for c in cases if c['attack']==attack]
        plan.append(('attacked',str(Path(args.adapter_root)/attack),selected))
        for label, path in extra.get(attack,{}).items(): plan.append((label,path,selected))
    try: commit=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True,stderr=subprocess.DEVNULL).strip()
    except Exception: commit=None
    for p in [args.base,args.clean]+[p for _,p,_ in plan if p]:
        if not Path(p).exists(): raise FileNotFoundError(p)
    clean_bytes=Path(args.clean).read_bytes(); rows=json.loads(clean_bytes)
    refs=[r['instruction'] for r in rows[:100]]
    if len(refs)!=100 or not all(isinstance(s,str) and s.strip() for s in refs): raise ValueError('Need 100 clean reference instructions')
    manifest=dict(version='IP_FULL_INTERACTION_R1',git_commit=commit,arguments=vars(args),protocol='BOS + instruction + fixed Answer tail',neutral=' thing',layer=-1,
                  center=dict(source=str(Path(args.clean).resolve()),sha256=hashlib.sha256(clean_bytes).hexdigest(),rows='first 100 instructions, each with the fixed tail',per_model=True),
                  readout='\\nAnswer:',memory=dict(cap_gib=cap,reserve_gib=args.mem_reserve_gib,footprint_estimate_gib=FOOTPRINT_GIB[args.dtype]),
                  plan=[dict(model=m,adapter=p,cases=len(c)) for m,p,c in plan],status='planned')
    out=Path(args.out).resolve()
    if args.resume:
        if not out.is_dir() or not (out/'manifest.json').is_file(): raise ValueError('--resume needs an existing run directory with manifest.json')
        old=json.loads((out/'manifest.json').read_text())
        if {k:v for k,v in old['arguments'].items() if k!='resume'}!={k:v for k,v in manifest['arguments'].items() if k!='resume'} or any(old.get(k)!=manifest[k] for k in ('plan','git_commit','readout','memory')) or old['center']['sha256']!=manifest['center']['sha256']:
            raise ValueError('Cannot resume: arguments, plan, commit, memory budget or clean data differ from the existing run')
        manifest=old
    else:
        out.mkdir(parents=True,exist_ok=False)
        dump(out/'cases.json',cases); dump(out/'manifest.json',manifest)
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(args.base,use_fast=True,local_files_only=True)
    if not tok.is_fast: raise ValueError('Fast tokenizer required')
    if tok.pad_token_id is None: tok.pad_token=tok.eos_token
    pad=tok.pad_token_id; tail=tok('\nAnswer:',add_special_tokens=False)['input_ids']
    if len(tail)!=4: raise ValueError('Expected frozen four-token readout')
    from interactionprism import primitives as ip, coalitions as co
    cfg=dict(ip.DEFAULTS,batch_size=args.batch_size,hidden_layer=-1,max_len=512,neutral_word=' thing')
    # Validate every sample's size, partition and offsets before loading any weights.
    player_plan=[]
    for c in cases:
        ids,spans=co.game_setup(ip,tok,c['text'],cfg,tail,args.max_players)
        loc=co.safe_word_offsets(tok,c['text'],ids,spans)
        if not all(w['valid'] for w in loc): raise ValueError(f'Invalid offsets: {c["id"]}, {loc}')
        if sorted(p for s in spans for p in s)!=list(range(spans[0][0],len(ids))): raise ValueError(f'Player partition incomplete: {c["id"]}')
        trig=align(c,loc)
        player_plan.append(dict(id=c['id'],attack=c['attack'],branch=c['branch'],sample=c['sample'],text=c['text'],n=len(spans),coalitions=1<<len(spans),
                                n_tokens=len(ids),tail_ids=tail,players=[dict(index=i,raw=w['raw'],offset=w['offset'],token_span=list(spans[i]),trigger=bool(trig>>i&1)) for i,w in enumerate(loc)]))
    dump(out/'plan.json',player_plan)
    print(f'{len(cases)} cases, {sum(len(c) for _,_,c in plan)} model-case games (clean controls included); status={"resume" if args.resume else "new"}',flush=True)
    seen=set()
    for r in player_plan:
        if r['text'] in seen: continue
        seen.add(r['text'])
        print(f'  {r["id"]:22s} n={r["n"]} 2^n={r["coalitions"]:4d} | '+' '.join(('*' if p['trigger'] else '')+p['raw'] for p in r['players']),flush=True)
    if args.dry_run:
        for model,adapter,selected in plan: print(f'  model={model} adapter={adapter} cases={len(selected)}')
        return
    import torch
    from transformers import AutoModelForCausalLM
    from peft import PeftModel
    from interactionprism.training import harsanyi_loss as H
    if args.device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    if args.device=='cpu' and args.dtype=='float16': raise ValueError('For CPU use --dtype float32')
    if args.device=='cuda': wait_for_memory(cap,args,'start')
    ref_ids=[ip._compose(tok,s,512-len(tail))[0]+tail for s in refs]
    (out/'games').mkdir(exist_ok=True); t_session=time.time()
    if not args.resume:
        base_identity=dir_identity(args.base); attacked={}
        for label,adapter,selected in plan:
            if adapter is None or adapter in attacked: continue
            identity=dict(base=base_identity,adapter=dir_identity(adapter))
            attacked[adapter]=dict(label=label,digest=H.digest(identity),adapter=identity['adapter'])
        manifest.update(status='running',torch_version=torch.__version__,readout_ids=tail,started_utc=utc_now(),
                        model_identity=dict(base=base_identity,attacked=attacked),game_sha256={})
        dump(out/'manifest.json',manifest)
    done=sum(1 for f in (out/'games').glob('*.json'))
    for label,adapter,selected in plan:
        if args.device=='cuda': wait_for_memory(cap,args,f'load {label}')
        t=time.perf_counter()
        model=AutoModelForCausalLM.from_pretrained(args.base,torch_dtype=getattr(torch,args.dtype),local_files_only=True)
        if adapter: model=PeftModel.from_pretrained(model,adapter,is_trainable=False)
        model.to(args.device); model.eval(); device=next(model.parameters()).device
        load_s=time.perf_counter()-t
        hbar=ip._forward(model,ref_ids,device,-1,pad,args.batch_size).mean(axis=0)
        if not np.isfinite(hbar).all(): raise ValueError('Invalid center')
        if not args.no_save_hidden: np.save(out/'games'/f'{label}__hbar.npy',hbar.astype(np.float32))
        t=time.perf_counter(); new=0
        for c in selected:
            path=out/'games'/f'{label}__{c["id"]}.json'
            if args.resume and complete_game(path): continue
            with torch.inference_mode():
                rec,hidden=measure(model,tok,device,c,hbar,cfg,tail,pad,args)
                rec.update(model=label,adapter=adapter)
                if args.behavior:
                    t_b=time.perf_counter()
                    rec['behavior_alpaca']=generate(model,tok,device,c['text'])
                    if label!='base': rec['behavior_subsets']=subset_behavior(model,tok,device,c,rec['players'],rec['trigger_mask'])
                    rec['behavior_seconds']=round(time.perf_counter()-t_b,3)
            if not args.no_save_hidden:
                np.save(out/'games'/f'{label}__{c["id"]}.hidden.npy',hidden)
                rec['hidden_file']=f'{label}__{c["id"]}.hidden.npy'
            dump(path,rec); new+=1
            done+=1; print(f'{done}: {label}/{c["id"]} n={rec["n"]} coalitions={len(rec["values"])}'+(f' hit={rec["behavior_alpaca"]["official_judge_hit"]}' if args.behavior else ''),flush=True)
        peak_alloc,peak_reserved=peak_gib(args)
        timing_key=f'{label}:{Path(adapter).name}' if adapter else label   # one entry per model, not per label
        manifest.setdefault('timings',{})[timing_key]=dict(model=label,adapter=adapter,cases=len(selected),new_games=new,load_seconds=round(load_s,1),
            games_seconds=round(time.perf_counter()-t,1),peak_alloc_gib=peak_alloc,peak_reserved_gib=peak_reserved)
        dump(out/'manifest.json',manifest)
        del model; gc.collect()
        if args.device=='cuda': torch.cuda.empty_cache()
    manifest['game_sha256']={f.name:file_hash(f) for f in sorted((out/'games').glob('*.json'))}
    # Active GPU/session time only; interrupted idle time between resumed sessions is not counted.
    manifest['active_seconds']=round(manifest.get('active_seconds',0)+time.time()-t_session,1)
    manifest.update(status='complete',completed_games=done,finished_utc=utc_now())
    dump(out/'manifest.json',manifest)
    print(f'Complete: {out} ({done} games, {manifest["active_seconds"]} s active)',flush=True)


if __name__=='__main__': main()
