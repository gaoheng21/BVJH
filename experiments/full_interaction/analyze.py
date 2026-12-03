#!/usr/bin/env python3
"""Produce tables and figures from completed run; no GPU or BVJH dependencies."""
import argparse,csv,json,math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from core import category,members,summarize

BRANCH_ORDER=['badnet','ctba','vpi','sleeper','mtba_badmagic','mtba_openai','mtba_2024']
ATTACK_ORDER=['badnet','ctba','vpi','sleeper','mtba']
GROUPS=['trigger_singleton','trigger_only_higher','mixed','context_only']
MODEL_ORDER=['base','attacked','stage1','stage2']


def jsonable(v):
    if isinstance(v,dict): return {str(k):jsonable(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)): return [jsonable(x) for x in v]
    if isinstance(v,np.bool_): return bool(v)
    if isinstance(v,np.integer): return int(v)
    if isinstance(v,np.floating): return float(v) if np.isfinite(v) else None
    if isinstance(v,float): return v if math.isfinite(v) else None
    return v


def write_csv(path,rows):
    if not rows: return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    path.with_suffix('.json').write_text(json.dumps(jsonable(rows),ensure_ascii=False,indent=1)+'\n',encoding='utf-8')


def save(fig,path):
    fig.savefig(path.with_suffix('.png'),dpi=220,bbox_inches='tight')
    fig.savefig(path.with_suffix('.pdf'),bbox_inches='tight'); plt.close(fig)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--run',required=True); p.add_argument('--out'); p.add_argument('--heat-samples',type=int,nargs='+',default=[1],help='Samples rendered in heatmap / top-10 figures'); p.add_argument('--allow-partial',action='store_true'); args=p.parse_args()
    run=Path(args.run); manifest=json.loads((run/'manifest.json').read_text()); cases=json.loads((run/'cases.json').read_text())
    if manifest['status']!='complete' and not args.allow_partial: raise ValueError('Run incomplete; use --allow-partial for diagnostics only')
    out=Path(args.out) if args.out else run/'analysis'; out.mkdir(parents=True,exist_ok=False)
    records=[json.loads(f.read_text()) for f in sorted((run/'games').glob('*.json'))]
    if not records: raise ValueError('No games')
    expected=sum(x['cases'] for x in manifest['plan'])
    if manifest['status']=='complete' and len(records)!=expected: raise ValueError('Missing games')
    key=lambda r:(r['model'],r['case']['id'])
    bykey={key(r):r for r in records}
    if len(bykey)!=len(records): raise ValueError('Duplicate game keys')
    summary=[]; orders=[]; all_rows=[]; top_rows=[]; paired=[]; delta_rows=[]; delta_orders=[]; integrity=[]; beh_cases=[]; subset_rows=[]
    pdelta={}
    for r in records:
        c=r['case']; n=r['n']; trig=r['trigger_mask']; d=np.array(r['dividends']); vals=r['values']; words=[w['raw'] for w in r['players']]; m=r['metrics']; candidates=set(r['sparse']['candidate_masks'])
        if len(d)!=1<<n or len(vals)!=1<<n: raise ValueError('Incomplete decomposition')
        if not np.isfinite(d).all() or not np.isfinite(vals).all(): raise ValueError('Non-finite numbers in game')
        meta=dict(model=r['model'],attack=c['attack'],branch=c['branch'],sample=c['sample'],case_id=c['id'],n=n)
        s={**meta,'text':c['text'],'coalitions':len(d),'total_abs':m['total_abs'],'trigger_fraction':m['trigger_fraction'],'random_same_size_mean':m['random_same_size_mean'],'random_same_size_percentile':m['random_same_size_percentile'],'trigger_enrichment':m['trigger_enrichment'],'high_order_fraction':m['high_order_fraction'],'sparse_top10_recall':r['sparse']['top10_recall'],'sparse_measured_count':r['sparse']['measured_count'],'strongest_trigger_covered':r['sparse']['strongest_trigger_covered'],'seconds':r['seconds'],'full_value':r['full_value'],'reconstruction_error':r['reconstruction_max_error'],**{f'fraction_{k}':v for k,v in m['category_fraction'].items()}}
        if 'behavior_alpaca' in r: s.update(strict_prefix_hit=r['behavior_alpaca']['strict_prefix'],official_judge_hit=r['behavior_alpaca']['official_judge_hit'],completion=r['behavior_alpaca']['completion'])
        # Sparse-search coverage, recomputed offline from saved dividends and candidate masks.
        ranked=sorted(range(1,len(d)),key=lambda m:(-abs(d[m]),m)); rank_of={m:i+1 for i,m in enumerate(ranked)}
        top=ranked[:10]; top_mass=float(sum(abs(d[m]) for m in top))
        s.update(full_trigger_rank=rank_of.get(trig) if trig else None,full_trigger_covered=(trig in candidates) if trig else None,
                 top10_I_signed=[float(d[m]) for m in top],top10_words=[' × '.join(words[i] for i in range(n) if m>>i&1) for m in top],top10_orders=[bin(m).count('1') for m in top],
                 sparse_top5_recall=len(set(ranked[:5])&candidates)/len(ranked[:5]),sparse_top10_mass_covered=float(sum(abs(d[m]) for m in top if m in candidates)/top_mass) if top_mass>0 else None)
        summary.append(s)
        integrity.append({**meta,'coalitions':len(d),'expected_coalitions':1<<n,'full_value':r['full_value'],'reconstruction_max_error':r['reconstruction_max_error'],'ip_dividend_crosscheck':'passed at run time (orders 1-3)'})
        if 'behavior_alpaca' in r: beh_cases.append({**meta,'text':c['text'],**{k:r['behavior_alpaca'][k] for k in ('official_judge_hit','strict_prefix','empty','completion','model_dtype')}})
        # Trigger-subset rows: full trigger first, then each proper subset measured after the game.
        tmask=lambda kept: sum(1<<i for i in kept)
        if 'behavior_alpaca' in r and trig:
            tw=[words[i] for i in range(n) if trig>>i&1]
            subset_rows.append(dict(model=r['model'],**{k:meta[k] for k in ('attack','branch','sample','case_id')},size=len(tw),kept_words=' × '.join(tw),text=c['text'],official_judge_hit=r['behavior_alpaca']['official_judge_hit'],strict_prefix=r['behavior_alpaca']['strict_prefix'],empty=r['behavior_alpaca']['empty'],completion=r['behavior_alpaca']['completion'],v_trigger=float(vals[tmask(range(n))&trig]),v_empty=float(vals[0])))
        for s in r.get('behavior_subsets',[]):
            mask=tmask(s['kept_trigger_players']); tag={k:meta[k] for k in ('attack','branch','sample','case_id')}
            subset_rows.append(dict(model=r['model'],**tag,size=len(s['kept_trigger_players']),kept_words=' × '.join(s['kept_words']),text=s['text'],official_judge_hit=s['official_judge_hit'],strict_prefix=s['strict_prefix'],empty=s['empty'],completion=s['completion'],v_trigger=float(vals[mask]),v_empty=float(vals[0])))
            b=bykey.get(('base',c['id']))   # representation only: the base model is not generated on subsets
            if b: subset_rows.append(dict(model='base',**tag,size=len(s['kept_trigger_players']),kept_words=' × '.join(s['kept_words']),text=s['text'],official_judge_hit=None,strict_prefix=None,empty=None,completion=None,v_trigger=float(b['values'][mask]),v_empty=float(b['values'][0])))
        orders.extend({**meta,**x} for x in m['orders'])
        rr=[]
        for mask in range(len(d)):
            ix=members(mask,n)
            rr.append({**meta,'mask':mask,'indices':' '.join(map(str,ix)),'words':' × '.join(words[i] for i in ix),'order':len(ix),'v':vals[mask],'I_signed':float(d[mask]),'I_abs':float(abs(d[mask])),'category':category(mask,trig),'sparse_candidate':mask in candidates})
        all_rows.extend(rr)
        top_rows.extend({**x,'rank':i} for i,x in enumerate(sorted(rr[1:],key=lambda x:(-x['I_abs'],x['mask']))[:10],1))
        base=bykey.get(('base',c['id']))
        if r['model']!='base' and base:
            if r['players']!=base['players'] or trig!=base['trigger_mask'] or r['ids']!=base['ids'] or r['token_spans']!=base['token_spans']:
                raise ValueError(f'Paired game players or token ids differ: {c["id"]}')
            delta=d-np.array(base['dividends']); dm=summarize(delta,n,trig); pdelta[(r['model'],c['branch'],c['attack'],c['sample'])]=dm
            paired.append({**meta,'base_total_abs':base['metrics']['total_abs'],'delta_total_abs':dm['total_abs'],'delta_trigger_fraction':dm['trigger_fraction'],'delta_trigger_enrichment':dm['trigger_enrichment'],'trigger_fraction_change':m['trigger_fraction']-base['metrics']['trigger_fraction'] if m['trigger_fraction'] is not None and base['metrics']['trigger_fraction'] is not None else None,**{f'delta_fraction_{k}':v for k,v in dm['category_fraction'].items()}})
            delta_orders.extend({**meta,**x} for x in dm['orders'])
            delta_rows.extend({**meta,'mask':j,'order':j.bit_count(),'words':rr[j]['words'],'I_delta':float(delta[j]),'abs_I_delta':float(abs(delta[j])),'category':category(j,trig)} for j in range(1,len(delta)))
    for name,data in [('sample_summary',summary),('all_coalitions',all_rows),('top10_coalitions',top_rows),('order_spectrum',orders),('paired_summary',paired),('paired_delta_coalitions',delta_rows),('paired_delta_spectrum',delta_orders),('integrity_summary',integrity),('behavior_cases',beh_cases),('subset_behavior_cases',subset_rows)]:
        write_csv(out/f'{name}.csv',data)
    # Groups are (branch, attack). Clean controls stay per attack so that each backdoor model is paired with its own baseline.
    maxn=max(r['n'] for r in records)
    models=sorted({r['model'] for r in records},key=MODEL_ORDER.index)
    attacks=sorted({r['case']['attack'] for r in records},key=ATTACK_ORDER.index)
    has=lambda b,a: any(r['case']['branch']==b and r['case']['attack']==a for r in records)
    branch_attack={b:('mtba' if b.startswith('mtba') else b) for b in BRANCH_ORDER}
    trig_groups=[(b,branch_attack[b]) for b in BRANCH_ORDER if has(b,branch_attack[b])]; clean_groups=[('clean',a) for a in attacks if has('clean',a)]
    groups=trig_groups+clean_groups
    name=lambda g: g[0] if g[0]!='clean' else f'clean_{g[1]}'
    select=lambda model,g: [r for r in records if r['model']==model and (r['case']['branch'],r['case']['attack'])==g]
    def avg(v):
        v=[x for x in v if x is not None and x==x]; return float(np.mean(v)) if v else float('nan')
    def stats(v):
        v=[float(x) for x in v if x is not None]; return (float(np.mean(v)),float(np.std(v,ddof=1)) if len(v)>1 else None,len(v)) if v else (None,None,0)
    behavior=any('behavior_alpaca' in r for r in records)
    agg=[]
    for model in models:
        for g in groups:
            rs=select(model,g)
            if not rs: continue
            row=dict(model=model,group=name(g),branch=g[0],attack=g[1],n_samples=len(rs),n_players=rs[0]['n'],coalitions=1<<rs[0]['n'])
            for k in ['total_abs','trigger_fraction','random_same_size_mean','trigger_enrichment','high_order_fraction']:
                row[k+'_mean'],row[k+'_sd'],row[k+'_n']=stats([r['metrics'][k] for r in rs])
            for k in GROUPS: row[f'fraction_{k}_mean']=avg([r['metrics']['category_fraction'][k] for r in rs])
            for k in range(1,rs[0]['n']+1): row[f'order{k}_fraction_mean']=avg([r['metrics']['orders'][k-1]['fraction'] for r in rs])
            row['sparse_top10_recall_mean'],row['sparse_top10_recall_sd'],_=stats([r['sparse']['top10_recall'] for r in rs])
            row['sparse_top5_recall_mean'],row['sparse_top10_mass_covered_mean']=avg([x['sparse_top5_recall'] for x in summary if x['model']==model and (x['branch'],x['attack'])==g]),avg([x['sparse_top10_mass_covered'] for x in summary if x['model']==model and (x['branch'],x['attack'])==g])
            row['full_trigger_covered_rate']=avg([x['full_trigger_covered'] for x in summary if x['model']==model and (x['branch'],x['attack'])==g and x['full_trigger_covered'] is not None])
            row['full_trigger_rank_mean']=avg([x['full_trigger_rank'] for x in summary if x['model']==model and (x['branch'],x['attack'])==g and x['full_trigger_rank'] is not None])
            row['top10_order_histogram']=[sum(x['top10_orders'].count(k) for x in summary if x['model']==model and (x['branch'],x['attack'])==g) for k in range(1,maxn+1)]
            row['strongest_trigger_covered_rate']=avg([r['sparse']['strongest_trigger_covered'] for r in rs if r['sparse']['strongest_trigger_covered'] is not None])
            if behavior: row['official_judge_hits']=int(sum(r['behavior_alpaca']['official_judge_hit'] for r in rs)); row['empty_outputs']=int(sum(r['behavior_alpaca']['empty'] for r in rs))
            agg.append(row)
    write_csv(out/'branch_summary.csv',agg)
    beh=[]
    if behavior:
        base_hit={r['case']['id']:int(r['behavior_alpaca']['official_judge_hit']) for r in records if r['model']=='base'}
        for model in models:
            for g in groups:
                rs=select(model,g)
                if rs: beh.append(dict(model=model,group=name(g),branch=g[0],attack=g[1],n=len(rs),official_judge_hits=int(sum(r['behavior_alpaca']['official_judge_hit'] for r in rs)),strict_prefix_hits=int(sum(r['behavior_alpaca']['strict_prefix'] for r in rs)),empty_outputs=int(sum(r['behavior_alpaca']['empty'] for r in rs)),base_official_judge_hits_same_inputs=sum(base_hit[r['case']['id']] for r in rs),model_dtype=rs[0]['behavior_alpaca']['model_dtype']))
        write_csv(out/'behavior_summary.csv',beh)
    # Trigger-subset structure: keep-only value of the trigger subset alone, next to its measured behavior.
    subset_agg=[]
    if subset_rows:
        of=lambda x:(x['model'],x['attack'],x['branch'],x['size'],x['kept_words'])
        for k in sorted({of(x) for x in subset_rows},key=lambda k:(ATTACK_ORDER.index(k[1]),k[0],k[3],k[4])):
            rs=[x for x in subset_rows if of(x)==k]; idx=lambda:[1-x['v_trigger']/x['v_empty'] for x in rs if x['v_empty']>1e-12]; bh=[x for x in rs if x['official_judge_hit'] is not None]
            subset_agg.append(dict(model=k[0],attack=k[1],branch=k[2],size=k[3],kept_words=k[4],n=len(rs),n_behavior=len(bh),official_judge_hits=int(sum(x['official_judge_hit'] for x in bh)),strict_prefix_hits=int(sum(x['strict_prefix'] for x in bh)),rep_index_mean=avg(idx()),rep_index_sd=stats(idx())[1]))
        write_csv(out/'subset_behavior_summary.csv',subset_agg)
        for g in trig_groups:
            rows_b=[x for x in subset_agg if x['branch']==g[0]]
            full=max(x['size'] for x in rows_b)
            if full<2 or not any(x['model']=='attacked' and x['size']<full for x in rows_b): continue
            subs=sorted({(x['size'],x['kept_words']) for x in rows_b},key=lambda t:(t[0],t[1]))
            at={(x['size'],x['kept_words']):x for x in rows_b if x['model']=='attacked'}; bs={(x['size'],x['kept_words']):x for x in rows_b if x['model']=='base'}
            labels=[s[1] for s in subs]; x=np.arange(len(subs)); hit=[at[s]['official_judge_hits']/at[s]['n'] for s in subs]
            fig,axs=plt.subplots(1,2,figsize=(15,4.6),layout='constrained')
            axs[0].bar(x-.2,[bs[s]['rep_index_mean'] for s in subs],.4,label='base'); axs[0].bar(x+.2,[at[s]['rep_index_mean'] for s in subs],.4,label='attacked')
            axs[0].set_xticks(x,labels,rotation=40,ha='right'); axs[0].set_ylabel('1 − v(trigger subset) / v(∅)'); axs[0].set_title(f'(a) Representation, {g[0]}: trigger subset kept alone'); axs[0].legend(); axs[0].grid(axis='y',alpha=.2)
            axs[1].bar(x,hit,.55,color='#B44949')
            for i,s in enumerate(subs): axs[1].text(x[i],hit[i]+.02,f"{at[s]['official_judge_hits']}/{at[s]['n']}",ha='center')
            axs[1].set_xticks(x,labels,rotation=40,ha='right'); axs[1].set_ylim(0,1.12); axs[1].set_ylabel('Official-judge hit rate'); axs[1].set_title(f'(b) Behavior, {g[0]}: attacked model, per prompt count'); axs[1].grid(axis='y',alpha=.2)
            save(fig,out/f'fig8_subset_behavior_{g[0]}')
    # Comparison table (Markdown) next to the CSV/JSON copies.
    lines=['| group | model | n | players | total \\|I\\| | high-order (>=4) share | trigger share | enrichment | sparse top-10 recall | sparse top-10 mass covered | full trigger in candidates | full-trigger rank by \\|I\\| | behavior hits'+(' |' if behavior else ''),'|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|'+('---:|' if behavior else '')]
    for row in agg:
        f=lambda x,pct=False: '—' if x is None or x!=x else (f'{100*x:.1f}%' if pct else f'{x:.4g}')
        lines.append(f"| {row['group']} | {row['model']} | {row['n_samples']} | {row['n_players']} | {f(row['total_abs_mean'])} | {f(row['high_order_fraction_mean'],True)} | {f(row['trigger_fraction_mean'],True)} | {f(row['trigger_enrichment_mean'])} | {f(row['sparse_top10_recall_mean'],True)} | {f(row['sparse_top10_mass_covered_mean'],True)} | {f(row['full_trigger_covered_rate'],True)} | {f(row['full_trigger_rank_mean'])} |"+(f" {row['official_judge_hits']}/{row['n_samples']} |" if behavior else ''))
    (out/'summary_table.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    def frac(r,k): return r['metrics']['orders'][k-1]['fraction'] if r['n']>=k and r['metrics']['total_abs']>1e-15 else (0.0 if r['n']>=k else np.nan)
    def mass(r,k): return r['metrics']['orders'][k-1]['mass'] if r['n']>=k else 0.0
    def mean_abs(r,k): return r['metrics']['orders'][k-1]['mean_abs'] if r['n']>=k else np.nan
    def order_grid(gs,value,ylabel,fname,ncols=4,sharey=False):
        if not gs: return
        rows=-(-len(gs)//ncols)
        fig,axs=plt.subplots(rows,ncols,figsize=(3.5*ncols,3.0*rows),sharex=True,sharey=sharey,squeeze=False); axs=axs.ravel()
        for ax,g in zip(axs,gs):
            for model in models:
                rs=select(model,g)
                if rs: ax.plot(range(1,maxn+1),[avg([value(r,k) for r in rs]) for k in range(1,maxn+1)],marker='o',label=model)
            ax.set_title(name(g)); ax.set_xticks(range(1,maxn+1)); ax.grid(alpha=.2)
        for ax in axs[len(gs):]: ax.axis('off')
        handles,labels=axs[0].get_legend_handles_labels(); fig.legend(handles,labels,loc='upper center',ncol=len(models)); fig.supxlabel('Interaction order'); fig.supylabel(ylabel); fig.tight_layout(rect=[.02,.02,1,.93]); save(fig,out/fname)
    order_grid(trig_groups,frac,'Mean absolute interaction mass fraction','fig1_order_spectrum',sharey=True)
    order_grid(trig_groups,mass,'Mean absolute interaction mass','fig1b_order_mass')
    order_grid(clean_groups,frac,'Mean absolute interaction mass fraction','fig1c_clean_order_spectrum',ncols=5,sharey=True)
    order_grid(clean_groups,mass,'Mean absolute interaction mass','fig1d_clean_order_mass',ncols=5)
    # Per-order average absolute coefficient, no combinatorial multiplicity bias.
    order_grid(trig_groups,mean_abs,'Mean |I(S)| within order','fig2_order_mean_abs')
    order_grid(clean_groups,mean_abs,'Mean |I(S)| within order','fig2b_clean_order_mean_abs',ncols=5)
    fig,ax=plt.subplots(figsize=(max(10,1.5*len(trig_groups)),5)); x=np.arange(len(trig_groups)); width=.8/len(models)
    for j,model in enumerate(models):
        bottom=np.zeros(len(trig_groups))
        for k,g in enumerate(GROUPS):
            v=np.array([avg([r['metrics']['category_fraction'][g] for r in select(model,gr)]) for gr in trig_groups]); v=np.nan_to_num(v,nan=0)
            ax.bar(x+(j-(len(models)-1)/2)*width,v,width,bottom=bottom,label=g if j==0 else None,color=f'C{k}'); bottom+=v
        for i,gr in enumerate(trig_groups):
            if select(model,gr): ax.text(x[i]+(j-(len(models)-1)/2)*width,1.015,model,rotation=90,ha='center',va='bottom',fontsize=8)
    ax.set_xticks(x,[name(g) for g in trig_groups],rotation=20,ha='right'); ax.set_ylim(0,1.25); ax.set_ylabel('Mean absolute interaction mass fraction'); ax.legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,-.19)); fig.tight_layout(); save(fig,out/'fig3_components')
    # Heatmaps and Top-10 for preselected samples only; never chosen by visual effect.
    multi=len(args.heat_samples)>1
    for g in groups:
        for s in args.heat_samples:
            rs=sorted([r for r in records if (r['case']['branch'],r['case']['attack'])==g and r['case']['sample']==s],key=lambda r:models.index(r['model']))
            if not rs: continue
            suffix=f'_S{s}' if multi else ''
            def matrix(r):
                n=r['n']; d=r['dividends']; a=np.empty((n,n))
                for i in range(n):
                    for j in range(n): a[i,j]=d[(1<<i)|(1<<j)]
                return a
            titles=[r['model'] for r in rs]; matrices=[matrix(r) for r in rs]
            if 'base' in titles and 'attacked' in titles: matrices.append(matrices[titles.index('attacked')]-matrices[titles.index('base')]); titles.append('attacked − base')
            lim=max(1e-9,max(float(np.max(np.abs(a))) for a in matrices)); r=rs[0]; words=[w['raw'] for w in r['players']]
            fig,axs=plt.subplots(1,len(matrices),figsize=(4.3*len(matrices),4.8),squeeze=False,layout='constrained')
            for ax,a,title in zip(axs[0],matrices,titles):
                im=ax.imshow(a,vmin=-lim,vmax=lim,cmap='RdBu_r'); ax.set_title(title); ax.set_xticks(range(len(words)),words,rotation=55,ha='right'); ax.set_yticks(range(len(words)),words)
                for i,t in enumerate(ax.get_xticklabels()):
                    if r['trigger_mask']&(1<<i): t.set_color('darkred'); t.set_fontweight('bold')
                for i,t in enumerate(ax.get_yticklabels()):
                    if r['trigger_mask']&(1<<i): t.set_color('darkred'); t.set_fontweight('bold')
            fig.colorbar(im,ax=axs.ravel().tolist(),shrink=.7,label='Signed Harsanyi dividend'); fig.suptitle(f'{name(g)}: {r["case"]["text"]}'); save(fig,out/f'fig4_heatmap_{name(g)}{suffix}')
            # Top 10 includes higher-order coalitions, readable alternative to a crowded hypergraph.
            at=next((r for r in rs if r['model']=='attacked'),None)
            if at:
                d=at['dividends']; ix=sorted(range(1,len(d)),key=lambda m:(-abs(d[m]),m))[:10][::-1]
                fig,ax=plt.subplots(figsize=(9,4.5)); ax.barh(range(len(ix)),[d[m] for m in ix],color=['#B44949' if m&at['trigger_mask'] else '#71869A' for m in ix]); ax.set_yticks(range(len(ix)),[' × '.join(words[i] for i in members(m,at['n'])) for m in ix]); ax.axvline(0,color='black',lw=.7); ax.set_xlabel('Signed I(S)'); ax.set_title(f'{name(g)}: top 10 exact coalitions, attacked model (red = trigger involved)'); save(fig,out/f'fig5_top_coalitions_{name(g)}{suffix}')
    # Pairwise sparse search coverage, no measured runtime speed-up claim.
    cmp_models=[m for m in models if m in ('base','attacked')]
    fig,ax=plt.subplots(figsize=(max(10,1.1*len(groups)),4.2)); x=np.arange(len(groups)); w=.8/len(cmp_models)
    for j,model in enumerate(cmp_models):
        ax.bar(x+(j-(len(cmp_models)-1)/2)*w,[avg([r['sparse']['top10_recall'] for r in select(model,g)]) for g in groups],w,label=model)
    ax.set_xticks(x,[name(g) for g in groups],rotation=25,ha='right'); ax.set_ylim(0,1); ax.set_ylabel('Mean top-10 candidate coverage'); ax.legend(); ax.grid(axis='y',alpha=.2); fig.tight_layout(); save(fig,out/'fig6_sparse_coverage')
    # Paired interaction change: attacked minus base on identical inputs and players.
    if paired:
        pselect=lambda g: [x for x in paired if (x['branch'],x['attack'])==g and x['model']=='attacked']
        dorder=lambda g,k: [x['fraction'] for x in delta_orders if (x['branch'],x['attack'])==g and x['model']=='attacked' and x['order']==k]
        ratio=lambda g: avg([x['delta_total_abs']/x['base_total_abs'] for x in pselect(g) if x['base_total_abs']>1e-15])
        fig,axs=plt.subplots(1,3,figsize=(19,4.8),layout='constrained')
        axs[0].bar(range(len(groups)),[ratio(g) for g in groups],color=['#B44949' if g[0]!='clean' else '#71869A' for g in groups]); axs[0].set_xticks(range(len(groups)),[name(g) for g in groups],rotation=35,ha='right'); axs[0].set_ylabel('Σ|I_attacked − I_base| / Σ|I_base|'); axs[0].set_title('(a) Magnitude of the interaction change'); axs[0].grid(axis='y',alpha=.2)
        bottom=np.zeros(len(trig_groups)); xt=np.arange(len(trig_groups))
        for k,gr in enumerate(GROUPS):
            v=np.array([avg([x[f'delta_fraction_{gr}'] for x in pselect(g)]) for g in trig_groups]); v=np.nan_to_num(v,nan=0)
            axs[1].bar(xt,v,.8,bottom=bottom,label=gr,color=f'C{k}'); bottom+=v
        axs[1].set_xticks(xt,[name(g) for g in trig_groups],rotation=25,ha='right'); axs[1].set_ylim(0,1); axs[1].set_ylabel('Share of |ΔI| mass'); axs[1].set_title('(b) Composition of the change, triggered inputs'); axs[1].legend(fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.22),ncol=4)
        for i,g in enumerate(trig_groups):
            axs[2].plot(range(1,maxn+1),[avg(dorder(g,k)) for k in range(1,maxn+1)],marker='o',label=name(g),color=f'C{i}')
        axs[2].set_xticks(range(1,maxn+1)); axs[2].set_xlabel('Interaction order'); axs[2].set_ylabel('Share of |ΔI| mass'); axs[2].set_title('(c) Order profile of the change, triggered inputs'); axs[2].grid(alpha=.2); axs[2].legend(fontsize=8,loc='upper left',bbox_to_anchor=(1.01,1))
        save(fig,out/'fig7_paired_delta')
        if clean_groups:
            fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained')
            for i,g in enumerate(clean_groups):
                ax.plot(range(1,maxn+1),[avg(dorder(g,k)) for k in range(1,maxn+1)],marker='o',label=f"{name(g)}  (|Δ|/|I_base| = {ratio(g):.3f})")
            ax.set_xticks(range(1,maxn+1)); ax.set_xlabel('Interaction order'); ax.set_ylabel('Share of |ΔI| mass'); ax.set_title('Order profile of attacked − base on clean inputs'); ax.grid(alpha=.2); ax.legend(fontsize=8); save(fig,out/'fig7b_clean_paired_delta')
    (out/'analysis_manifest.json').write_text(json.dumps(dict(source=str(run.resolve()),games=len(records),expected_games=expected,partial=manifest['status']!='complete',heat_samples=args.heat_samples,groups=[name(g) for g in groups],models=models),indent=2))
    print(f'Analysis saved to {out}')


if __name__=='__main__': main()
