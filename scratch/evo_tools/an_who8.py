# Descent of a late group: share of its genes that comes from a founder, and the births at which its muscle, nerve and drive changed.
import sys,numpy as np,collections
from an_who import *
from an_who2 import K,M,load
from an_who3 import rows
def main(d,T,founders):
    B,F,s=load(d); at={int(c):i for i,c in enumerate(B['child'])}; fam,org,_=lineage(B,K)
    x=rows(s,T); st=x[(x['flag']&1)>0]; ids=[int(i) for i in st['id']]
    print(f"tick {T}: strokers {len(ids)}, with all parts in the genes {K(st['cls']).sum()}; families {collections.Counter(fam.get(i,-1) for i in ids).most_common(5)}")
    # share of founders
    def share(i,f,memo):
        "iterative, a body's genes from founder f by descent"
        stack=[i]
        while stack:
            j=stack[-1]
            if j in memo: stack.pop(); continue
            if j==f: memo[j]=1.; stack.pop(); continue
            if j not in at or j<f: memo[j]=0.; stack.pop(); continue
            r=B[at[j]]; p=[int(r['pa'])]+([int(r['pb'])] if r['pb'] else []); need=[q for q in p if q not in memo]
            if need: stack+=need
            else: memo[j]=sum(memo[q] for q in p)/len(p); stack.pop()
        return memo[i]
    for f in founders:
        m={}; v=np.array([share(i,f,m) for i in ids]); print(f"  founder {f}: mean share of the genes by descent {v.mean():.4f}, bodies with any {np.mean(v>0):.2f}")
    # common ancestors: bodies that are ancestors of all
    cnt=collections.Counter()
    for i in ids:
        seen=set(); stack=[i]
        while stack:
            j=stack.pop()
            if j in seen: continue
            seen.add(j)
            if j in at:
                r=B[at[j]]; stack+=[int(r['pa'])]+([int(r['pb'])] if r['pb'] else [])
        cnt.update(seen)
    for q in (1.,.8,.6):
        l=[j for j,n in cnt.items() if n>=q*len(ids)]
        if l: j=max(l); print(f"  youngest body that is an ancestor of {q:.0%} of them: {j} born {B['tick'][at[j]] if j in at else 0}")
    # walk back along the parent that has the parts
    i=collections.Counter(ids); main_=[k for k in ids if fam.get(k,-1)==collections.Counter(fam.get(q,-1) for q in ids).most_common(1)[0][0]]; j=main_[len(main_)//2]; step=0; print(f"  line of {j} (of the largest family), births where muscle, nerve, drive or parts change by more than a tenth:")
    while j in at and step<4000:
        r=B[at[j]]; c=r['c']; a=r['a']; b=r['b']; par=[(a,int(r['pa']))]+([(b,int(r['pb']))] if r['pb'] else [])
        v=lambda g:np.r_[g['muscle'],g['neural'],np.abs(g['w0']).max(),g['nodes']/50.]
        dist=[np.abs(v(g)-v(c)).sum()-(1. if (g['cls']&15)==15 else 0)-(.3 if (g['cls']&12)==12 else 0) for g,_ in par]; g,p=par[int(np.argmin(dist))]
        if (np.abs(v(g)-v(c))>.1*np.maximum(v(c),.01)).any() or (g['cls']&15)!=(c['cls']&15):
            print(f"    tick {r['tick']} cell {r['cell']} {p}>{j} {KIND[r['kind']]}{' two parents' if r['pb'] else ''}: kind {g['cls']&15}>{c['cls']&15} muscle {g['muscle']:.3f}>{c['muscle']:.3f} nerve {g['neural']:.3f}>{c['neural']:.3f} parts {g['nodes']}>{c['nodes']} drive {np.round(g['w0'],2)}>{np.round(c['w0'],2)} photo {c['photo']:.2f} gut {c['gut']:.2f} mineral {c['mineral']:.2f}")
        j=p; step+=1
    print('  oldest',j,'steps',step)
main(sys.argv[1],int(sys.argv[2]),[int(q) for q in sys.argv[3:]])
