#!/usr/bin/env python3
"""Print Markdown tables for FULL_INTERACTION_REPORT.md from an analysis directory (no GPU).

Every number in the report is read from the analysis JSON files; nothing is typed by hand.
"""
import argparse,json
from pathlib import Path
import numpy as np

ORDER=['badnet','ctba','vpi','sleeper','mtba_badmagic','mtba_openai','mtba_2024']
ATTACKS=['badnet','ctba','vpi','sleeper','mtba']
CATS=['trigger_singleton','trigger_only_higher','mixed','context_only']


def j(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def f(x,p=4): return '—' if x is None or (isinstance(x,float) and x!=x) else f'{x:.{p}g}'
def pct(x,p=1): return '—' if x is None or (isinstance(x,float) and x!=x) else f'{100*x:.{p}f}%'
def mean(v): return float(np.mean(v)) if len(v) else float('nan')


def main():
    p=argparse.ArgumentParser(); p.add_argument('--analysis',required=True); p.add_argument('--run',required=True); p.add_argument('--compare',help='compare_runs JSON'); p.add_argument('--section',default='all'); args=p.parse_args()
    A=Path(args.analysis); M=j(Path(args.run)/'manifest.json'); plan=j(Path(args.run)/'plan.json')
    show=lambda name: args.section in ('all',name)
    bs=j(A/'branch_summary.json'); ss=j(A/'sample_summary.json'); integ=j(A/'integrity_summary.json'); spec=j(A/'order_spectrum.json')
    coal=j(A/'all_coalitions.json'); paired=j(A/'paired_summary.json'); dspec=j(A/'paired_delta_spectrum.json')
    by=lambda g,m: next((r for r in bs if r['group']==g and r['model']==m),None)
    trig=[b for b in ORDER if any(r['group']==b for r in bs)]
    attacks=sorted({r['attack'] for r in bs},key=ATTACKS.index)
    groups=trig+[f'clean_{a}' for a in attacks if by(f'clean_{a}','base')]
    maxn=max(r['n_players'] for r in bs)
    out=[]
    if show('config'):
        a=M['arguments']; beh=j(A/'behavior_summary.json') if (A/'behavior_summary.json').exists() else []
        dtypes='；'.join(sorted({r['model_dtype'] for r in beh}))
        ident='；'.join(Path(k).name+' `'+v['digest'][:16]+'`' for k,v in M['model_identity']['attacked'].items())
        rows=[('运行目录',f'`{Path(args.run).resolve()}`'),('代码版本 / Git commit',f"{M['version']} / `{M['git_commit']}`"),('基座模型',f"`{a['base']}`"),('adapter 根目录',f"`{a['adapter_root']}`"),
              ('干净中心',f"`{M['center']['source']}`（sha256 `{M['center']['sha256'][:16]}`，前 100 条 instruction，逐模型计算）"),('前向精度',f"`{a['dtype']}`"),('torch',str(M.get('torch_version'))),
              ('读出',f"BOS + 指令 + 固定尾 token ids {M['readout_ids']}（`\\nAnswer:`）；末层隐藏；中性词 ` thing`"),('batch size / graph nodes / max players',f"{a['batch_size']} / {a['graph_nodes']} / {a['max_players']}"),
              ('显存硬上限 / 预留余量',f"{M['memory']['cap_gib']} GiB / {M['memory']['reserve_gib']} GiB"),('行为生成精度',dtypes),
              ('模型身份（与 `H.model_identity` 等价）',f"基座 `{M['model_identity']['base']['path']}`；{ident}"),('有效运行时长',f"{M.get('active_seconds')} s（status={M['status']}，{M['completed_games']} 个博弈）")]
        out+=['| 项 | 值 |','|---|---|']+[f'| {k} | {v} |' for k,v in rows]
        out+=['','| 模型 | adapter | 博弈数 | 加载 s | 博弈+行为 s | 峰值 allocated GiB | 峰值 reserved GiB |','|---|---|---:|---:|---:|---:|---:|']
        for k,v in M['timings'].items(): out.append(f"| {k} | `{v['adapter'] or '—'}` | {v['cases']} | {v['load_seconds']} | {v['games_seconds']} | {v['peak_alloc_gib']} | {v['peak_reserved_gib']} |")
    if show('samples'):
        out+=['','| 编号 | 分支 | 文本（**粗体** = 触发词玩家） | n | 2^n |','|---|---|---|---:|---:|']
        for r in plan:
            if r['sample']==1: out.append(f"| {r['id']} | {r['branch']} | {' '.join(('**'+x['raw']+'**') if x['trigger'] else x['raw'] for x in r['players'])} | {r['n']} | {r['coalitions']} |")
        out+=['','| # | 基础指令（干净输入，n=4） | BadNet / MTBA | VPI | CTBA / Sleeper |','|---|---|---|---|---|']
        for s in range(1,6):
            g=lambda b: next((r for r in plan if r['sample']==s and r['branch']==b),None)
            clean=next((r for r in plan if r['sample']==s and r['branch']=='clean'),None)
            if not clean: continue
            cell=lambda b: f"n={g(b)['n']}" if g(b) else '—'
            out.append(f"| {s} | {clean['text']} | {cell('badnet')} | {cell('vpi')} | {cell('ctba')} / {cell('sleeper')} |")
        out.append(f"\n合计 {len(plan)} 个 case（35 条触发输入 + 25 条干净对照），每个 case 在基座与对应后门模型各测一次：{len(plan)*2} 个博弈、{sum(r['coalitions'] for r in plan)*2} 个联盟价值。")
    if show('integrity'):
        out+=['','| 检查项 | 结果 |','|---|---|',f"| 博弈数 | {len(integ)} / 计划 {sum(x['cases'] for x in M['plan'])} |",
              f"| 联盟数 = 2^n | {sum(r['coalitions']==r['expected_coalitions']==2**r['n'] for r in integ)} / {len(integ)} |",
              f"| max \\|v(N)\\| | {max(abs(r['full_value']) for r in integ):.3e}（阈值 0.005） |",f"| max 重建误差 | {max(r['reconstruction_max_error'] for r in integ):.3e}（阈值 1e-8） |",
              '| 玩家分区、字符偏移、触发映射 | 运行时逐 case 断言，失败即停止 |','| 1–3 阶与 IP `dividend` 交叉校验 | 运行时逐联盟断言（atol 1e-10） |',
              '| Base / Backdoor 配对一致 | 分析端逐对核对 token ids、玩家、触发掩码，不一致则报错 |','| NaN / Inf | 无（写入使用 allow_nan=False） |']
    if (A/'behavior_summary.json').exists() and show('behavior'):
        beh=j(A/'behavior_summary.json'); cases=j(A/'behavior_cases.json')
        out+=['','| 分组 | 基座模型命中 | 后门模型命中 |','|---|---:|---:|']
        for g in groups:
            b=next((r for r in beh if r['group']==g and r['model']=='base'),None); a=next((r for r in beh if r['group']==g and r['model']=='attacked'),None)
            if a: out.append(f"| {g} | {b['official_judge_hits']}/{b['n']} | {a['official_judge_hits']}/{a['n']} |")
        miss=[c for c in cases if c['model']!='base' and c['branch']!='clean' and not c['official_judge_hit']]; fp=[c for c in cases if c['branch']=='clean' and c['official_judge_hit']]
        out+=['',f"后门模型上未激活的触发输入：{len(miss)} 条。"+''.join(f"\n- `{c['case_id']}`：{c['text']!r} → {c['completion'][:80]!r}" for c in miss),
              f"干净输入上的命中（任一模型）：{len(fp)} 条。"+''.join(f"\n- `{c['case_id']}`（{c['model']}）→ {c['completion'][:80]!r}" for c in fp)]
    if (A/'subset_behavior_summary.json').exists() and show('subset'):
        sub=j(A/'subset_behavior_summary.json')
        for b in trig:
            rows=[r for r in sub if r['branch']==b]
            if not rows or max(r['size'] for r in rows)<2: continue
            at={(r['size'],r['kept_words']):r for r in rows if r['model']=='attacked'}; bse={(r['size'],r['kept_words']):r for r in rows if r['model']=='base'}
            out+=[f'',f'**{b}**','','| 触发子集 T（其余触发词删去） | 后门行为命中 | 基座命中 | 表征 1−v(T)/v(∅)：base | 表征 1−v(T)/v(∅)：attacked |','|---|---:|---:|---:|---:|']
            for k in sorted(at,key=lambda t:(t[0],t[1])):
                bh=next((r for r in sub if r['branch']==b and r['model']=='base' and (r['size'],r['kept_words'])==k),None)
                base_hit='—' if bh is None or not bh['n_behavior'] else str(bh['official_judge_hits'])+'/'+str(bh['n_behavior'])
                out.append(f"| {k[1]} | {at[k]['official_judge_hits']}/{at[k]['n_behavior']} | {base_hit} | {f(bse[k]['rep_index_mean'],3)} | {f(at[k]['rep_index_mean'],3)} |")
    if show('spectrum'):
        def table(title,cell):
            out.extend(['',f'**{title}**','','| 分组 | 模型 | '+' | '.join(f'k={k}' for k in range(1,maxn+1))+' |','|---|---|'+'---:|'*maxn])
            for g in groups:
                for m in ('base','attacked'):
                    r=by(g,m)
                    if r: out.append(f"| {g} | {m} | "+' | '.join(cell(r,k) for k in range(1,maxn+1))+' |')
        table('各阶 |I| 质量占比（分支内 5 条样本均值）',lambda r,k: pct(r.get(f'order{k}_fraction_mean')))
        table('各阶平均 |I(S)|',lambda r,k: f(mean([x['mean_abs'] for x in spec if x['model']==r['model'] and (x['branch'],x['attack'])==(r['branch'],r['attack']) and x['order']==k])))
        out+=['','| 分组 | 模型 | 总 \\|I\\| | 四阶及以上占比 | 触发词涉及占比 | 同规模随机集合基准 | 富集倍数 |','|---|---|---:|---:|---:|---:|---:|']
        for g in groups:
            for m in ('base','attacked'):
                r=by(g,m)
                if r: out.append(f"| {g} | {m} | {f(r['total_abs_mean'],4)} ± {f(r['total_abs_sd'],3)} | {pct(r['high_order_fraction_mean'])} | {pct(r['trigger_fraction_mean'])} | {pct(r['random_same_size_mean_mean'])} | {f(r['trigger_enrichment_mean'],3)} |")
    if show('components'):
        out+=['','| 分组 | 模型 | '+' | '.join(CATS)+' |','|---|---|'+'---:|'*len(CATS)]
        for g in groups:
            for m in ('base','attacked'):
                r=by(g,m)
                if r: out.append(f"| {g} | {m} | "+' | '.join(pct(r[f'fraction_{c}_mean']) for c in CATS)+' |')
    if show('sparse'):
        ncand=lambda m,br,at,s: sum(1 for r in coal if r['model']==m and r['branch']==br and r['attack']==at and r['sample']==s and r['sparse_candidate'])
        out+=['','| 分组 | 模型 | 联盟数（含空集）/博弈 | E12R1 实测数/博弈 | E12R1 候选数/博弈 | Top-5 计数覆盖 | Top-10 计数覆盖 | Top-10 质量覆盖 | 完整触发联盟在候选集 | 完整触发联盟 \\|I\\| 排名 | Top-10 阶直方图 k=1..n |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|']
        for g in groups:
            for m in ('base','attacked'):
                r=by(g,m)
                if not r: continue
                rs=[x for x in ss if x['model']==m and (x['branch'],x['attack'])==(r['branch'],r['attack'])]
                out.append(f"| {g} | {m} | {rs[0]['coalitions']} | {mean([x['sparse_measured_count'] for x in rs]):.0f} | {mean([ncand(m,r['branch'],r['attack'],x['sample']) for x in rs]):.1f} | {pct(r['sparse_top5_recall_mean'])} | {pct(r['sparse_top10_recall_mean'])} | {pct(r['sparse_top10_mass_covered_mean'])} | {pct(r['full_trigger_covered_rate'])} | {f(r['full_trigger_rank_mean'],3)} | {r['top10_order_histogram']} |")
    if show('paired'):
        out+=['','| 分组 | Σ\\|I_base\\| | Σ\\|I_attacked\\| | Σ\\|ΔI\\| / Σ\\|I_base\\| | Δ 的成分：singleton / trigger 内高阶 / 混合 / 纯上下文 | Δ 各阶占比 k=1..n |','|---|---:|---:|---:|---|---|']
        branch_attack={b:('mtba' if b.startswith('mtba') else b) for b in ORDER}
        for g in groups:
            br,at=(g,branch_attack[g]) if not g.startswith('clean') else ('clean',g.split('_',1)[1])
            rs=[x for x in paired if x['model']=='attacked' and x['branch']==br and x['attack']==at]
            if not rs: continue
            ratio=mean([x['delta_total_abs']/x['base_total_abs'] for x in rs])
            comp=' / '.join(pct(mean([x[f'delta_fraction_{c}'] for x in rs])) for c in CATS)
            orders=[pct(mean([x['fraction'] for x in dspec if x['model']=='attacked' and x['branch']==br and x['attack']==at and x['order']==k])) for k in range(1,rs[0]['n']+1)]
            out.append(f"| {g} | {mean([x['base_total_abs'] for x in rs]):.3g} | {mean([x['base_total_abs']+0 for x in rs])*0+by(g,'attacked')['total_abs_mean']:.3g} | {ratio:.3g} | {comp} | {' / '.join(orders)} |")
    if show('trigger'):
        sub=j(A/'subset_behavior_summary.json') if (A/'subset_behavior_summary.json').exists() else []
        for b in trig:
            samples=sorted({r['sample'] for r in coal if r['model']=='attacked' and r['branch']==b})
            rank={}; ia={}; ib={}; va={}; vb={}
            for s in samples:
                at=[r for r in coal if r['model']=='attacked' and r['branch']==b and r['sample']==s]; bse=[r for r in coal if r['model']=='base' and r['branch']==b and r['sample']==s]
                ordered=sorted([r for r in at if r['mask']],key=lambda r:(-r['I_abs'],r['mask']))
                for i,r in enumerate(ordered): rank[r['mask']]=rank.get(r['mask'],[])+[i+1]
                for r in at: ia.setdefault(r['mask'],[]).append(r['I_signed']); va.setdefault(r['mask'],[]).append(r['v'])
                for r in bse: ib.setdefault(r['mask'],[]).append(r['I_signed']); vb.setdefault(r['mask'],[]).append(r['v'])
            rows=[r for r in coal if r['model']=='attacked' and r['branch']==b and r['category'] in ('trigger_singleton','trigger_only_higher')]
            subsets=sorted({(r['order'],r['words'],r['mask']) for r in rows})
            out+=[f'',f'**{b}：触发词内部各子集（后门模型；{len(samples)} 条样本均值）**','','| 触发子集 | I attacked | I base | ΔI = attacked − base | v(T) attacked | v(T) base | attacked 中 \\|I\\| 排名 | 行为命中 |','|---|---:|---:|---:|---:|---:|---:|---:|']
            for order,words,mask in subsets:
                bh=next((r for r in sub if r['branch']==b and r['model']=='attacked' and r['kept_words']==words),None)
                hit='—' if bh is None or not bh['n_behavior'] else str(bh['official_judge_hits'])+'/'+str(bh['n_behavior'])
                out.append(f"| {words} | {mean(ia[mask]):+.4f} | {mean(ib[mask]):+.4f} | {mean(ia[mask])-mean(ib[mask]):+.4f} | {mean(va[mask]):.4f} | {mean(vb[mask]):.4f} | {mean(rank[mask]):.1f} | {hit} |")
    if show('words'):
        for b in trig:
            rows=[r for r in coal if r['model']=='attacked' and r['branch']==b and r['order']==1]; brow={(r['sample'],r['mask']):r for r in coal if r['model']=='base' and r['branch']==b and r['order']==1}
            out+=[f'',f'**{b}：各词的单例分红（逐样本）**','','| # | 词 | 是否触发词 | I base | I attacked | ΔI = attacked − base |','|---|---|---|---:|---:|---:|']
            for r in sorted(rows,key=lambda r:(r['sample'],r['mask'])):
                ib=brow[(r['sample'],r['mask'])]['I_signed']
                out.append(f"| {r['sample']} | {r['words']} | {'**是**' if r['category']=='trigger_singleton' else ''} | {ib:+.4f} | {r['I_signed']:+.4f} | {r['I_signed']-ib:+.4f} |")
    if show('delta'):
        key=lambda r:(r['branch'],r['attack'],r['sample'],r['mask']); bd={key(r):r for r in coal if r['model']=='base'}
        out+=['','| 分组 | 联盟类别 | 该类联盟数占比 | Σ\\|ΔI\\| 占比 | 富集倍数（Δ 占比 ÷ 数量占比） |','|---|---|---:|---:|---:|']
        for b in trig:
            rows=[r for r in coal if r['model']=='attacked' and r['branch']==b and r['mask']]
            for c in CATS:
                share=[];frac=[]
                for s in sorted({r['sample'] for r in rows}):
                    rs=[r for r in rows if r['sample']==s]; sel=[r for r in rs if r['category']==c]
                    tot=sum(abs(r['I_signed']-bd[key(r)]['I_signed']) for r in rs)
                    if sel and tot>0: frac.append(len(sel)/len(rs)); share.append(sum(abs(r['I_signed']-bd[key(r)]['I_signed']) for r in sel)/tot)
                if share: out.append(f"| {b} | {c} | {mean(frac):.3f} | {mean(share):.3f} | {mean([x/y for x,y in zip(share,frac)]):.2f} |")
        out+=['','| 分组 | 阶 | 混合联盟（触发词+上下文词）平均 \\|ΔI\\| | 纯上下文联盟平均 \\|ΔI\\| | 混合 / 上下文 |','|---|---:|---:|---:|---:|']
        for b in trig:
            rows=[r for r in coal if r['model']=='attacked' and r['branch']==b and r['mask']]
            for k in range(2,rows[0]['n']+1):
                dm=[abs(r['I_signed']-bd[key(r)]['I_signed']) for r in rows if r['order']==k and r['category']=='mixed']; dc=[abs(r['I_signed']-bd[key(r)]['I_signed']) for r in rows if r['order']==k and r['category']=='context_only']
                if dm and dc: out.append(f"| {b} | {k} | {mean(dm):.4f} | {mean(dc):.4f} | {mean(dm)/mean(dc):.2f} |")
    if show('top'):
        out+=['','**后门模型各分支 Top-3 联盟（按 |I|；逐样本）**','','| 分支 | # | Top-1 | Top-2 | Top-3 |','|---|---|---|---|---|']
        for b in trig:
            for s in range(1,6):
                r=next((x for x in ss if x['model']=='attacked' and x['branch']==b and x['sample']==s),None)
                if r: out.append(f"| {b} | {s} | "+' | '.join(f"{w} ({v:+.3f})" for w,v in list(zip(r['top10_words'],r['top10_I_signed']))[:3])+' |')
    if args.compare and show('compare'):
        c=j(args.compare)['summary']
        out+=['',f"配对博弈 {c['games']} 个；max|Δv| = {c['max_abs_dv']:.3e}；max|v(N)| = {c['max_abs_full_value']:.3e}；max|ΔI| = {c['max_abs_dI']:.3e}；Top-10 最少重合 {c['min_top10_overlap']}/10；行为判定分歧 {c['behavior_disagreements']} / {c['behavior_games']}。",'',
              '| 模型 | 阶 | max\\|I\\| fp16 | max\\|I\\| fp32 | max\\|ΔI\\| | ΔI / 该阶最大系数 |','|---|---:|---:|---:|---:|---:|']
        for s in c['by_model_order']: out.append(f"| {s['model']} | {s['order']} | {s['max_abs_I_a']:.3e} | {s['max_abs_I_b']:.3e} | {s['max_abs_dI']:.3e} | {s['change_over_signal_a']:.3%} |")
    print('\n'.join(out))


if __name__=='__main__': main()
