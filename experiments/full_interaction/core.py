"""Pure numerical functions, independent of torch and the BVJH checkout."""
import itertools
import math
import numpy as np


def members(mask, n):
    return tuple(i for i in range(n) if mask & (1 << i))


def mobius(values):
    a = np.asarray(values,dtype=np.float64).copy()
    if a.ndim != 1 or len(a)==0 or len(a)&(len(a)-1) or not np.isfinite(a).all():
        raise ValueError('Expected finite complete power-of-two vector')
    for i in range(len(a).bit_length()-1):
        step = 1 << i
        a.reshape(-1,2*step)[:,step:] -= a.reshape(-1,2*step)[:,:step]
    return a


def zeta(dividends):
    a = np.array(dividends,dtype=np.float64,copy=True)
    for i in range(len(a).bit_length()-1):
        step=1<<i
        a.reshape(-1,2*step)[:,step:] += a.reshape(-1,2*step)[:,:step]
    return a


def category(mask, trigger):
    if not mask: return 'empty'
    if not mask & trigger: return 'context_only'
    if mask & ~trigger: return 'mixed'
    return 'trigger_singleton' if mask.bit_count()==1 else 'trigger_only_higher'


def summarize(dividends, n, trigger):
    a=np.abs(dividends); total=float(a[1:].sum()); eps=1e-15
    order=[]
    for k in range(1,n+1):
        m=[j for j in range(1,1<<n) if j.bit_count()==k]
        mass=float(a[m].sum())
        order.append(dict(order=k,count=math.comb(n,k),mass=mass,mean_abs=mass/len(m),fraction=mass/total if total>eps else None))
    groups={c:0.0 for c in ('trigger_singleton','trigger_only_higher','mixed','context_only')}
    for j in range(1,1<<n): groups[category(j,trigger)]+=float(a[j])
    fractions={k:v/total if total>eps else None for k,v in groups.items()}
    def involvement(t): return float(sum(a[j] for j in range(1,1<<n) if j&t)/total) if total>eps else None
    ratio=involvement(trigger)
    null=[involvement(sum(1<<i for i in t)) for t in itertools.combinations(range(n),trigger.bit_count())] if trigger and total>eps else []
    return dict(total_abs=total,orders=order,category_mass=groups,category_fraction=fractions,
                trigger_fraction=ratio,random_same_size_mean=float(np.mean(null)) if null else None,
                random_same_size_percentile=float(np.mean(np.array(null)<=ratio)) if null else None,
                trigger_enrichment=ratio/float(np.mean(null)) if null and np.mean(null)>eps else None,
                high_order_fraction=sum(x['mass'] for x in order if x['order']>=4)/total if total>eps else None)
