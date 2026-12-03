#!/usr/bin/env python3
"""Verify one run directory end to end: game files, hashes, coalition counts, hidden states, analysis outputs."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1<<20),b''): h.update(block)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(); p.add_argument('--run',required=True); p.add_argument('--analysis',default='analysis'); args=p.parse_args()
    run=Path(args.run); A=run/args.analysis; problems=[]; info={}
    m=json.loads((run/'manifest.json').read_text()); plan=json.loads((run/'plan.json').read_text())
    if m['status']!='complete': problems.append(f"manifest status {m['status']}")
    expected=sum(x['cases'] for x in m['plan']); games=sorted((run/'games').glob('*.json'))
    if len(games)!=expected: problems.append(f'{len(games)} game files, expected {expected}')
    if len(plan)*2!=expected: problems.append('plan does not cover two models per case')
    for name,digest in m.get('game_sha256',{}).items():
        f=run/'games'/name
        if not f.is_file() or sha(f)!=digest: problems.append(f'game hash mismatch: {name}')
    coalitions=0; recon=0.0; fullv=0.0; hidden_ok=0; maxn=0; paired=0
    by={}
    for f in games:
        r=json.loads(f.read_text()); n=r['n']; c=r['case']
        if len(r['values'])!=1<<n or len(r['dividends'])!=1<<n: problems.append(f'{f.name}: coalition count')
        if not np.isfinite(r['values']).all() or not np.isfinite(r['dividends']).all(): problems.append(f'{f.name}: non-finite')
        d=np.array(r['dividends']); z=d.copy()
        for i in range(n):
            step=1<<i; z.reshape(-1,2*step)[:,step:]+=z.reshape(-1,2*step)[:,:step]
        err=float(np.max(np.abs(z-np.array(r['values'])))); recon=max(recon,err); fullv=max(fullv,abs(r['full_value']))
        if err>1e-8: problems.append(f'{f.name}: reconstruction {err}')
        if abs(r['full_value'])>0.005: problems.append(f'{f.name}: v(N) {r["full_value"]}')
        if 'hidden_file' in r:
            h=np.load(run/'games'/r['hidden_file'])
            if h.shape==((1<<n)+1,4096): hidden_ok+=1
            else: problems.append(f'{f.name}: hidden shape {h.shape}')
        coalitions+=1<<n; maxn=max(maxn,n); by[(r['model'],r['adapter'],c['id'])]=r
    for (model,adapter,cid),r in by.items():
        if model=='base': continue
        b=by.get(('base',None,cid))
        if b is None: problems.append(f'no base pair for {cid}'); continue
        if b['ids']!=r['ids'] or b['players']!=r['players'] or b['token_spans']!=r['token_spans'] or b['trigger_mask']!=r['trigger_mask']: problems.append(f'pair mismatch {cid}')
        paired+=1
    info.update(run=str(run.resolve()),status=m['status'],games=len(games),expected_games=expected,paired_games=paired,coalition_values=coalitions,max_players=maxn,
                max_reconstruction_error=recon,max_abs_full_value=fullv,hidden_state_files_ok=hidden_ok,active_seconds=m.get('active_seconds'),dtype=m['arguments']['dtype'])
    if A.is_dir():
        png={f.name for f in A.glob('*.png')}; pdf={f.name for f in A.glob('*.pdf')}; csv={f.stem for f in A.glob('*.csv')}; js={f.stem for f in A.glob('*.json')}-{'analysis_manifest'}
        if {x[:-4] for x in png}!={x[:-4] for x in pdf}: problems.append('PNG/PDF figure sets differ')
        if csv!=js: problems.append(f'CSV/JSON table sets differ: {sorted(csv^js)}')
        zero=[f.name for f in A.iterdir() if f.is_file() and f.stat().st_size==0]
        if zero: problems.append(f'empty files: {zero}')
        info.update(figures_png=len(png),figures_pdf=len(pdf),tables_csv=len(csv),tables_json=len(js))
    else: problems.append('analysis directory missing')
    info['problems']=problems; info['ok']=not problems
    (run/'INTEGRITY_CHECK.json').write_text(json.dumps(info,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps(info,indent=2,ensure_ascii=False))


if __name__=='__main__': main()
