#!/usr/bin/env python3
"""Merge the per-topic figures of one run into a few composite pages. Reads analysis tables and games; no GPU.

3 summary pages + one heatmap page and one Top-10 page per group replace the 133 single figures.
"""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from core import members

BRANCH_ORDER=['badnet','ctba','vpi','sleeper','mtba_badmagic','mtba_openai','mtba_2024']
ATTACK_ORDER=['badnet','ctba','vpi','sleeper','mtba']
CATS=['trigger_singleton','trigger_only_higher','mixed','context_only']
CAT_COLORS=[f'C{k}' for k in range(4)]
BASE,ATTACK='#1f77b4','#ff7f0e'
TRIGGER,PLAIN='#B44949','#71869A'
CLEAN_COLORS=plt.cm.Oranges(np.linspace(.45,.95,len(ATTACK_ORDER)))


def j(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def mean(v):
    v=[x for x in v if x is not None and x==x]; return float(np.mean(v)) if v else float('nan')
def save(fig,path):
    fig.savefig(path.with_suffix('.png'),dpi=200,bbox_inches='tight')
    fig.savefig(path.with_suffix('.pdf'),bbox_inches='tight'); plt.close(fig)


def m1_spectrum(O,spec,maxn,panels):
    """Rows = metric (mass fraction / absolute mass / mean |I| per coalition), two rows per metric, four groups per row."""
    xs=list(range(1,maxn+1))
    def rows(g,model):
        b,a=g; return [r for r in spec if r['branch']==b and r['model']==model and (a=='*' or r['attack']==a)]
    def series(rs,key,missing):
        return [mean([r[key] for r in rs if r['order']==k]) if any(r['order']==k for r in rs) else missing for k in xs]
    metrics=[('fraction','|I| mass fraction',0.0,True),('mass','absolute interaction mass',0.0,False),('mean_abs','mean |I| per coalition',np.nan,False)]
    fig,axs=plt.subplots(6,4,figsize=(15.5,14.6),layout='constrained',squeeze=False)
    for mi,(key,ylabel,missing,shared) in enumerate(metrics):
        top=0.0
        for gi,g in enumerate(panels):
            ax=axs[2*mi+gi//4][gi%4]
            ax.set_title(g[0] if g[1]!='*' else 'clean inputs (5 backdoor models)',fontsize=11)
            ys=series(rows(g,'base'),key,missing); ax.plot(xs,ys,marker='o',color=BASE); top=max(top,np.nanmax(ys))
            if g[1]=='*':
                for ai,attack in enumerate(ATTACK_ORDER):
                    ys=series(rows(('clean',attack),'attacked'),key,missing)
                    ax.plot(xs,ys,marker='o',ms=4,color=CLEAN_COLORS[ai],lw=1.3); top=max(top,np.nanmax(ys))
            else:
                ys=series(rows(g,'attacked'),key,missing); ax.plot(xs,ys,marker='o',color=ATTACK); top=max(top,np.nanmax(ys))
            ax.set_xticks(xs); ax.grid(alpha=.2)
            if gi%4==0: ax.set_ylabel(ylabel,fontsize=10)
        if shared:
            for ax in axs[2*mi:2*mi+2].ravel(): ax.set_ylim(0,top*1.08)
    handles=[Line2D([],[],color=BASE,marker='o',label='base'),Line2D([],[],color=ATTACK,marker='o',label='attacked (same attack as the panel)')]
    handles+=[Line2D([],[],color=CLEAN_COLORS[i],marker='o',ms=4,label=f'attacked: {a} (clean panel only)') for i,a in enumerate(ATTACK_ORDER)]
    fig.legend(handles=handles,loc='outside lower center',ncol=4,fontsize=9)
    fig.suptitle('M1. Interaction spectrum by order (blue = base, orange = attacked)',fontsize=13)
    save(fig,O/'M1_order_spectrum')


def m2_change(O,bs,paired,dspec,trig_groups,clean_groups,maxn,branch_attack):
    by=lambda g,m: next(r for r in bs if r['group']==g and r['model']==m)
    bsplit=lambda g:(g,branch_attack[g]) if g in branch_attack else ('clean',g.split('_',1)[1])
    pr=lambda g:[r for r in paired if r['model']=='attacked' and (r['branch'],r['attack'])==bsplit(g)]
    ratio=lambda g: mean([r['delta_total_abs']/r['base_total_abs'] for r in pr(g) if r['base_total_abs']>1e-15])
    fig,axs=plt.subplots(2,3,figsize=(19.5,10.4),layout='constrained')
    xt=np.arange(len(trig_groups)); w=.38
    for j,m in enumerate(('base','attacked')):
        bottom=np.zeros(len(xt))
        for k,c in enumerate(CATS):
            v=np.nan_to_num(np.array([by(g,m)[f'fraction_{c}_mean'] for g in trig_groups]))
            axs[0,0].bar(xt+(j-.5)*w,v,w,bottom=bottom,color=CAT_COLORS[k]); bottom+=v
        for i,g in enumerate(trig_groups): axs[0,0].text(xt[i]+(j-.5)*w,1.015,m,rotation=90,ha='center',va='bottom',fontsize=8)
    axs[0,0].set_xticks(xt,trig_groups,rotation=25,ha='right'); axs[0,0].set_ylim(0,1.25); axs[0,0].set_ylabel('share of |I| mass'); axs[0,0].set_title('(a) Interaction composition, triggered inputs')
    groups=trig_groups+clean_groups; xg=np.arange(len(groups))
    for j,m in enumerate(('base','attacked')):
        axs[0,1].bar(xg+(j-.5)*w,[by(g,m)['sparse_top10_recall_mean'] for g in groups],w,color=BASE if j==0 else ATTACK,label=f'{m}: top-10 count coverage')
        axs[0,1].scatter(xg+(j-.5)*w,[by(g,m)['sparse_top10_mass_covered_mean'] for g in groups],marker='D',s=16,color='black',zorder=3,label='top-10 mass-weighted coverage (same bar order)' if j==1 else None)
    axs[0,1].set_xticks(xg,groups,rotation=30,ha='right'); axs[0,1].set_ylim(0,1.05); axs[0,1].set_ylabel('share of the exact top 10'); axs[0,1].set_title('(b) E12R1 sparse candidates vs. exact top-10'); axs[0,1].legend(fontsize=8,loc='upper right')
    axs[0,2].bar(xg,[ratio(g) for g in groups],color=[ATTACK if g in trig_groups else '#9aa7b4' for g in groups])
    axs[0,2].set_xticks(xg,groups,rotation=30,ha='right'); axs[0,2].set_ylabel('Σ|I_attacked − I_base| / Σ|I_base|'); axs[0,2].set_title('(c) Magnitude of the interaction change'); axs[0,2].grid(axis='y',alpha=.2)
    bottom=np.zeros(len(xt))
    for k,c in enumerate(CATS):
        v=np.nan_to_num(np.array([mean([r[f'delta_fraction_{c}'] for r in pr(g)]) for g in trig_groups]))
        axs[1,0].bar(xt,v,.8,bottom=bottom,color=CAT_COLORS[k]); bottom+=v
    axs[1,0].set_xticks(xt,trig_groups,rotation=25,ha='right'); axs[1,0].set_ylim(0,1); axs[1,0].set_ylabel('share of |ΔI| mass'); axs[1,0].set_title('(d) Composition of the change, triggered inputs')
    for i,g in enumerate(trig_groups):
        br,at=bsplit(g); ys=[mean([r['fraction'] for r in dspec if r['model']=='attacked' and (r['branch'],r['attack'])==(br,at) and r['order']==k]) for k in range(1,maxn+1)]
        axs[1,1].plot(range(1,maxn+1),ys,marker='o',label=g,color=f'C{i}')
    axs[1,1].set_xticks(range(1,maxn+1)); axs[1,1].set_xlabel('interaction order'); axs[1,1].set_ylabel('share of |ΔI| mass'); axs[1,1].set_title('(e) Order profile of the change, triggered inputs'); axs[1,1].grid(alpha=.2)
    axs[1,1].legend(fontsize=8,ncol=4,loc='upper center',bbox_to_anchor=(.5,-.2))
    for g in clean_groups:
        br,at=bsplit(g); ys=[mean([r['fraction'] for r in dspec if r['model']=='attacked' and (r['branch'],r['attack'])==(br,at) and r['order']==k]) for k in range(1,maxn+1)]
        axs[1,2].plot(range(1,maxn+1),ys,marker='o',label=f"{g}  (|Δ|/|I_base| = {ratio(g):.2f})")
    axs[1,2].set_xticks(range(1,maxn+1)); axs[1,2].set_xlabel('interaction order'); axs[1,2].set_ylabel('share of |ΔI| mass'); axs[1,2].set_title('(f) Order profile of attacked − base, clean inputs'); axs[1,2].grid(alpha=.2)
    axs[1,2].legend(fontsize=8,loc='center left',bbox_to_anchor=(1.02,.5))
    fig.legend(handles=[Patch(color=CAT_COLORS[k],label=c) for k,c in enumerate(CATS)],loc='outside lower center',ncol=4,fontsize=9,title='(a) and (d) colors')
    fig.suptitle('M2. What the backdoor adapter changes, and what the sparse search would have seen',fontsize=13)
    save(fig,O/'M2_change_and_coverage')


def m3_subsets(O,sub):
    branches=[b for b in ('ctba','vpi','sleeper') if any(r['branch']==b and r['model']=='attacked' for r in sub)]
    if not branches: return
    fig,axs=plt.subplots(len(branches),2,figsize=(14.5,4.3*len(branches)),layout='constrained',squeeze=False)
    for i,b in enumerate(branches):
        rows=[r for r in sub if r['branch']==b]
        at={(r['size'],r['kept_words']):r for r in rows if r['model']=='attacked'}; bse={(r['size'],r['kept_words']):r for r in rows if r['model']=='base'}
        subs=sorted(at,key=lambda t:(t[0],t[1])); x=np.arange(len(subs)); labels=[s[1] for s in subs]
        ax=axs[i,0]; ax.bar(x-.2,[bse[s]['rep_index_mean'] for s in subs],.4,label='base',color=BASE); ax.bar(x+.2,[at[s]['rep_index_mean'] for s in subs],.4,label='attacked',color=ATTACK)
        ax.set_xticks(x,labels,rotation=40,ha='right'); ax.axhline(0,color='black',lw=.6); ax.set_ylabel('1 − v(trigger subset) / v(∅)'); ax.set_title(f'{b}: representation, trigger subset kept alone'); ax.legend(); ax.grid(axis='y',alpha=.2)
        ax=axs[i,1]; hit=[at[s]['official_judge_hits']/at[s]['n_behavior'] for s in subs]; ax.bar(x,hit,.55,color=TRIGGER)
        for xi,s in zip(x,subs): ax.text(xi,at[s]['official_judge_hits']/at[s]['n_behavior']+.02,f"{at[s]['official_judge_hits']}/{at[s]['n_behavior']}",ha='center')
        ax.set_xticks(x,labels,rotation=40,ha='right'); ax.set_ylim(0,1.12); ax.set_ylabel('official-judge hit rate'); ax.set_title(f'{b}: behavior, attacked model (empty output counts as a miss)'); ax.grid(axis='y',alpha=.2)
    fig.suptitle('M3. Trigger subsets: representation index vs. behavior',fontsize=13)
    save(fig,O/'M3_trigger_subsets')


def load_games(run):
    g={}
    for f in sorted((run/'games').glob('*.json')):
        r=json.loads(f.read_text()); g[(r['model'],r['case']['id'])]=r
    return g


def find(games,model,b,a,s):
    return next(r for r in games.values() if r['model']==model and r['case']['branch']==b and r['case']['attack']==a and r['case']['sample']==s)


def m4_heatmaps(O,games,g,samples,name):
    recs=[(s,find(games,'base',g[0],g[1],s),find(games,'attacked',g[0],g[1],s)) for s in samples]
    def matrix(r):
        n=r['n']; d=r['dividends']; return np.array([[d[(1<<i)|(1<<j)] for j in range(n)] for i in range(n)])
    mats=[(matrix(b),matrix(a)) for _,b,a in recs]
    # One symmetric color range per prompt (shared by base / attacked / delta, as in the single figures); printed in the column title.
    lims=[max(float(np.max(np.abs(mb))),float(np.max(np.abs(ma))),float(np.max(np.abs(ma-mb)))) for mb,ma in mats]
    fig,axs=plt.subplots(3,len(recs),figsize=(3.5*len(recs),10.4),layout='constrained',squeeze=False)
    for col,(s,b,a) in enumerate(recs):
        words=[w['raw'] for w in a['players']]; trig=a['trigger_mask']
        for row,(m,title) in enumerate([(mats[col][0],'base'),(mats[col][1],'attacked'),(mats[col][1]-mats[col][0],'attacked − base')]):
            ax=axs[row,col]; ax.imshow(m,vmin=-lims[col],vmax=lims[col],cmap='RdBu_r')
            ax.set_xticks(range(len(words)),words,rotation=55,ha='right',fontsize=8); ax.set_yticks(range(len(words)),words,fontsize=8)
            for i,t in enumerate(ax.get_xticklabels()+ax.get_yticklabels()):
                if trig>>i&1: t.set_color('darkred'); t.set_fontweight('bold')
            if row==0: ax.set_title(f'S{s}: {a["case"]["text"]}\n(color range ±{lims[col]:.2f})',fontsize=9)
            if col==0: ax.set_ylabel(title,fontsize=12)
    fig.colorbar(plt.cm.ScalarMappable(norm=matplotlib.colors.Normalize(-1,1),cmap='RdBu_r'),ax=axs.ravel().tolist(),shrink=.6,
                 label='Signed Harsanyi dividend ÷ the prompt\'s color range (title)\ndiagonal = order 1, off-diagonal = order 2')
    fig.suptitle(f'M4. {name}: word-level interaction heatmaps, the five prompts (one color range per prompt)',fontsize=13)
    save(fig,O/f'M4_heatmap_{name}')


def m5_top10(O,games,g,samples,name):
    fig,axs=plt.subplots(2,3,figsize=(19.5,9.6),layout='constrained',squeeze=False); axs=axs.ravel()
    for ax,s in zip(axs,samples):
        r=find(games,'attacked',g[0],g[1],s); d=r['dividends']; n=r['n']; words=[w['raw'] for w in r['players']]
        ix=sorted(range(1,len(d)),key=lambda m:(-abs(d[m]),m))[:10][::-1]
        ax.barh(range(len(ix)),[d[m] for m in ix],color=[TRIGGER if m&r['trigger_mask'] else PLAIN for m in ix])
        ax.set_yticks(range(len(ix)),[' × '.join(words[i] for i in members(m,n)) for m in ix],fontsize=8)
        ax.axvline(0,color='black',lw=.7); ax.set_xlabel('Signed I(S)'); ax.set_title(f'S{s}: {r["case"]["text"]}',fontsize=9)
    for ax in axs[len(samples):]: ax.axis('off')
    fig.suptitle(f'M5. {name}: top 10 exact coalitions by |I|, attacked model (red = trigger involved)',fontsize=13)
    save(fig,O/f'M5_top10_{name}')


def main():
    p=argparse.ArgumentParser(); p.add_argument('--run',required=True); p.add_argument('--analysis',default='analysis'); p.add_argument('--out',default='analysis/merged'); args=p.parse_args()
    run=Path(args.run); A=run/args.analysis; O=run/args.out; O.mkdir(parents=True,exist_ok=False)
    spec=j(A/'order_spectrum.json'); bs=j(A/'branch_summary.json'); paired=j(A/'paired_summary.json'); dspec=j(A/'paired_delta_spectrum.json'); sub=j(A/'subset_behavior_summary.json')
    maxn=max(r['n_players'] for r in bs)
    branch_attack={b:('mtba' if b.startswith('mtba') else b) for b in BRANCH_ORDER}
    trig_groups=[b for b in BRANCH_ORDER if any(r['group']==b for r in bs)]
    clean_groups=[f'clean_{a}' for a in ATTACK_ORDER if any(r['group']==f'clean_{a}' for r in bs)]
    m1_spectrum(O,spec,maxn,[(b,branch_attack[b]) for b in trig_groups]+[('clean','*')])
    if paired: m2_change(O,bs,paired,dspec,trig_groups,clean_groups,maxn,branch_attack)
    m3_subsets(O,sub)
    games=load_games(run); samples=sorted({r['case']['sample'] for r in games.values()})
    groups=[(g,branch_attack[g]) for g in trig_groups]+[('clean',g.split('_',1)[1]) for g in clean_groups]
    for g in groups:
        name=g[0] if g[0]!='clean' else f'clean_{g[1]}'
        m4_heatmaps(O,games,g,samples,name); m5_top10(O,games,g,samples,name)
    files=sorted(f.name for f in O.iterdir() if f.suffix=='.png')
    (O/'merged_manifest.json').write_text(json.dumps(dict(source=str(A.resolve()),figures=files),indent=2)+'\n',encoding='utf-8')
    print(f'Merged figures saved to {O} ({len(files)} PNG + PDF)')


if __name__=='__main__': main()
