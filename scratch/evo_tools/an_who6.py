# What the winners had: descendants (alive at the end of a window) of every grown body, compared inside the same cell, against the traits of the body.
import sys,numpy as np,pandas as pd,collections
from an_who import *
from an_who2 import K,M,load
from an_who3 import rows
rng=np.random.default_rng(3)
def descend(B,s,t1,t2):
    "expected number of living descendants (self included) at t2 of every body alive at t1; genes of two parents count half"
    x=rows(s,t1); y=rows(s,t2); w=collections.Counter({int(i):1. for i in y['id']}); 
    m=np.flatnonzero((B['tick']>t1)&(B['tick']<=t2)); m=m[np.argsort(B['child'][m],kind='stable')][::-1]
    for i in m:
        v=w.pop(int(B['child'][i]),0.)
        if not v: continue
        if B['pb'][i]: w[int(B['pa'][i])]+=.5*v; w[int(B['pb'][i])]+=.5*v
        else: w[int(B['pa'][i])]+=v
    return x,np.array([w.get(int(i),0.) for i in x['id']])
def genes(B):
    "photo and gut genes of every body ever born"
    return {int(c):(p,g,a) for c,p,g,a in zip(B['child'],B['c']['photo'],B['c']['gut'],B['c']['mineral'])}
def table(d,t1,t2):
    B,F,s=load(d); x,w=descend(B,s,t1,t2); gen=genes(B); k=K(x['cls']); cells=np.unique(x['cell'][k]); use=(x['nodes']>=3)&(x['place']<4)&np.isin(x['cell'],cells)&np.array([int(i) in gen for i in x['id']])
    x,w,k=x[use],w[use],k[use]; ge=np.array([gen[int(i)] for i in x['id']]); print(f"\n{t1}-{t2}: {len(x)} grown bodies in the {len(cells)} cells of the group; descendants per body: group {w[k].mean():.3f} ({k.sum()}), others {w[~k].mean():.3f}")
    c=x['cls']&15; print('  by kind (parts1 muscle2 nerve4 drive8):',{int(q):(int((c==q).sum()),round(float(w[c==q].mean()),2)) for q in np.unique(c)})
    T={'group (all 4 parts)':k,'muscle > 0.02':x['muscle']>.02,'nerve > 0':x['neural']>1e-4,'gut > 0.02':ge[:,1]>.02,'photo gene':ge[:,0],'mineral gene':ge[:,2],'log2 parts':np.log2(x['nodes']),'density/10':x['rho']/10,'log2 carbon':np.log2(np.maximum(x['bio'],1)),'reserve':x['res'],'old':x['sen'],'on the bed':x['place']==1}
    N=list(T); X=np.stack([np.asarray(T[n],float) for n in N],1); u,ci=np.unique(x['cell'],return_inverse=True); n=np.bincount(ci).astype(float)
    dm=lambda v:v-(np.bincount(ci,v)/n)[ci]
    Y=dm(w); Z=np.stack([dm(X[:,j]) for j in range(X.shape[1])],1)
    A=np.zeros((len(u),len(N),len(N))); b=np.zeros((len(u),len(N)))
    np.add.at(A,ci,Z[:,:,None]*Z[:,None,:]); np.add.at(b,ci,Z*Y[:,None])
    f=lambda W:(np.linalg.lstsq(np.tensordot(W,A,1),W@b,rcond=None)[0],(W@b)/np.maximum(np.diagonal(np.tensordot(W,A,1)),1e-12))
    m,o=f(np.ones(len(u))); R=[f(np.bincount(rng.integers(0,len(u),len(u)),minlength=len(u)).astype(float)) for _ in range(1000)]
    q=lambda i,j:np.percentile([r[i][j] for r in R],[2.5,97.5])
    print('  trait: mean in group, in others | alone in the cell: descendants per unit (95 % by cells) | with all others together')
    for j,nm in enumerate(N):
        a,z=q(1,j),q(0,j); print(f"  {nm:20s} {X[k,j].mean():8.3f} {X[~k,j].mean():8.3f} | {o[j]:+.3f} ({a[0]:+.3f}..{a[1]:+.3f}){'*' if a[0]*a[1]>0 else ' '} | {m[j]:+.3f} ({z[0]:+.3f}..{z[1]:+.3f}){'*' if z[0]*z[1]>0 else ' '}")
def stocks(d,t0,T):
    "Of which bodies alive at t0 do the living come from: the largest stocks and how they do"
    B,F,s=load(d); x=rows(s,t0); W={int(i):{int(i):1.} for i in x['id']}
    for i in np.flatnonzero((B['tick']>t0)&(B['tick']<=T[-1])):
        a=W.get(int(B['pa'][i]),{})
        if B['pb'][i]:
            v=collections.defaultdict(float)
            for q in (a,W.get(int(B['pb'][i]),{})):
                for k,p in q.items(): v[k]+=.5*p
            a={k:p for k,p in v.items() if p>.03}
        W[int(B['child'][i])]=a
    Z={}
    for t in T:
        z=collections.Counter()
        for i in rows(s,t)['id']:
            for k,p in W.get(int(i),{}).items(): z[k]+=p
        Z[t]=z
    top=[k for k,_ in sum((collections.Counter(dict(Z[t].most_common(6))) for t in T),collections.Counter()).most_common(14)]
    row={int(r['id']):r for r in x}; g=genes(B)
    print('stocks: one body alive at',t0,'and its living descendants at',T)
    for k in top:
        r=row[k]; print(f"  {k} cell {r['cell']} parts {r['nodes']} kind {r['cls']&15} muscle {r['muscle']:.3f} nerve {r['neural']:.3f} photo {g.get(k,(np.nan,)*3)[0]:.2f} gut {g.get(k,(np.nan,)*3)[1]:.2f} rho {r['rho']:.0f} |",' '.join('%.0f'%Z[t][k] for t in T))
if __name__=='__main__':
    if sys.argv[1]=='table': [table(sys.argv[2],int(a),int(b)) for a,b in (q.split('-') for q in sys.argv[3:])]
    else: stocks(sys.argv[2],int(sys.argv[3]),[int(q) for q in sys.argv[4:]])
