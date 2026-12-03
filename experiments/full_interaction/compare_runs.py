#!/usr/bin/env python3
"""Compare two run directories game by game: repeatability floor or dtype sensitivity. No GPU."""
import argparse,csv,json
from pathlib import Path
import numpy as np


def load(run):
    out={}
    for f in sorted((Path(run)/'games').glob('*.json')):
        r=json.loads(f.read_text()); out[(r['model'],r['case']['id'])]=r
    return out


def main():
    p=argparse.ArgumentParser(); p.add_argument('--a',required=True); p.add_argument('--b',required=True); p.add_argument('--out',required=True); p.add_argument('--labels',nargs=2,default=['a','b']); args=p.parse_args()
    A=load(args.a); B=load(args.b); keys=sorted(set(A)&set(B))
    if not keys: raise ValueError('No shared games')
    rows=[]
    for k in keys:
        a,b=A[k],B[k]; n=a['n']; la,lb=args.labels
        if a['ids']!=b['ids'] or a['players']!=b['players']: raise ValueError(f'Unpaired game {k}')
        va,vb=np.array(a['values']),np.array(b['values']); da,db=np.array(a['dividends']),np.array(b['dividends'])
        order=np.array([bin(i).count('1') for i in range(len(da))])
        top=lambda d:set((np.argsort(-np.abs(d[1:]))[:10]+1).tolist())
        row=dict(model=k[0],case_id=k[1],attack=a['case']['attack'],branch=a['case']['branch'],n=n,coalitions=1<<n,
                 full_value_a=float(va[-1]),full_value_b=float(vb[-1]),max_abs_dv=float(np.max(np.abs(va-vb))),
                 max_abs_I_a=float(np.max(np.abs(da[1:]))),max_abs_I_b=float(np.max(np.abs(db[1:]))),max_abs_dI=float(np.max(np.abs(da[1:]-db[1:]))),
                 total_abs_a=float(np.abs(da[1:]).sum()),total_abs_b=float(np.abs(db[1:]).sum()),top10_overlap=len(top(da)&top(db)),
                 sparse_top10_recall_a=a['sparse']['top10_recall'],sparse_top10_recall_b=b['sparse']['top10_recall'])
        if 'behavior_alpaca' in a and 'behavior_alpaca' in b:
            row.update(behavior_hit_a=int(a['behavior_alpaca']['official_judge_hit']),behavior_hit_b=int(b['behavior_alpaca']['official_judge_hit']),
                       behavior_agree=int(a['behavior_alpaca']['official_judge_hit']==b['behavior_alpaca']['official_judge_hit']))
        for o in range(1,n+1):
            m=order==o
            row[f'order{o}_max_abs_I_{la}']=float(np.max(np.abs(da[m]))); row[f'order{o}_max_abs_I_{lb}']=float(np.max(np.abs(db[m]))); row[f'order{o}_max_abs_dI']=float(np.max(np.abs(da[m]-db[m])))
        rows.append(row)
    out=Path(args.out); out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r))); w.writeheader(); w.writerows(rows)
    # Per model and order: the largest change relative to the largest coefficient of that order.
    summary=[]
    for model in sorted({r['model'] for r in rows}):
        for o in range(1,max(r['n'] for r in rows)+1):
            rs=[r for r in rows if r['model']==model and r['n']>=o]
            if not rs: continue
            sig_a=max(r[f'order{o}_max_abs_I_{args.labels[0]}'] for r in rs); sig_b=max(r[f'order{o}_max_abs_I_{args.labels[1]}'] for r in rs)
            dif=max(r[f'order{o}_max_abs_dI'] for r in rs)
            summary.append(dict(model=model,order=o,games=len(rs),max_abs_I_a=sig_a,max_abs_I_b=sig_b,max_abs_dI=dif,change_over_signal_a=dif/sig_a if sig_a>0 else None,change_over_signal_b=dif/sig_b if sig_b>0 else None))
    beh=[r for r in rows if 'behavior_agree' in r]
    total=dict(games=len(rows),max_abs_dv=max(r['max_abs_dv'] for r in rows),max_abs_full_value=max(max(abs(r['full_value_a']),abs(r['full_value_b'])) for r in rows),
               max_abs_dI=max(r['max_abs_dI'] for r in rows),min_top10_overlap=min(r['top10_overlap'] for r in rows),
               behavior_games=len(beh),behavior_disagreements=sum(1 for r in beh if not r['behavior_agree']) if beh else None,by_model_order=summary)
    out.with_suffix('.json').write_text(json.dumps(dict(a=args.a,b=args.b,labels=args.labels,summary=total,rows=rows),indent=1)+'\n',encoding='utf-8')
    print(f"{len(rows)} paired games | max|dv|={total['max_abs_dv']:.3e} | max|v(N)|={total['max_abs_full_value']:.3e} | max|dI|={total['max_abs_dI']:.3e} | min top-10 overlap={total['min_top10_overlap']} | behavior disagreements={total['behavior_disagreements']}")
    print(f"{'model':9s} {'order':5s} {'max|I| a':>10s} {'max|I| b':>10s} {'max|dI|':>10s} {'dI/signal':>10s}")
    for s in summary: print(f"{s['model']:9s} {s['order']:<5d} {s['max_abs_I_a']:10.3e} {s['max_abs_I_b']:10.3e} {s['max_abs_dI']:10.3e} {(s['change_over_signal_a'] if s['change_over_signal_a'] is not None else float('nan')):10.3f}")


if __name__=='__main__': main()
