# Chance or disadvantage: descendants of a group against descendants of like bodies of the same cells, and what usually becomes of a family of that size.
import sys,numpy as np,pandas as pd,collections
from an_who import *
from an_who2 import K,M,load
rng=np.random.default_rng(11)
def rows(s,t): x=s[(s['tick']==t)&((s['flag']&8)>0)]; return x
def carry(B,ids,W,t1,t2):
    "gene share of the start sets in every body born in (t1,t2]; W: bodies x sets"
    pos={int(i):k for k,i in enumerate(ids)}; m=np.flatnonzero((B['tick']>t1)&(B['tick']<=t2)); A=np.zeros((len(ids)+len(m),W.shape[1]),np.float32); A[:len(ids)]=W; n=len(ids)
    for i in m:
        a=pos.get(int(B['pa'][i]),-1); b=pos.get(int(B['pb'][i]),-1) if B['pb'][i] else None
        v=A[a] if a>=0 else 0.
        if b is not None: v=.5*v+.5*(A[b] if b>=0 else 0.)
        A[n]=v; pos[int(B['child'][i])]=n; n+=1
    return pos,A
def pairs(B,F,s,t1,t2,sel,ctl,R=400):
    "sets: 0 the group, 1..R like bodies drawn from the same cells (same number per cell and class of parts)"
    x=rows(s,t1); g=np.flatnonzero(sel(x)); c=np.flatnonzero(ctl(x)); key=lambda q:q['cell'].astype(int)*2+(q['nodes']>=3)
    by=collections.defaultdict(list); [by[k].append(i) for k,i in zip(key(x[c]),c)]
    use=[(i,by[k]) for i,k in zip(g,key(x[g])) if by.get(k)]
    sp=F[(F.fate==2)&(F.tick<=t2)].id.unique(); sleeping=set(F[(F.fate==2)&(F.tick<=t2)].id)-set(F[(F.fate==3)&(F.tick<=t2)].id)
    ids=x['id']; W=np.zeros((len(ids),1+R),np.float32)
    for i,l in use:
        W[i,0]=1
        for k,j in enumerate(rng.choice(l,R)): W[j,1+k]+=1
    # bodies that come out of spores within the window keep no share: they were not alive at t1
    pos,A=carry(B,ids,W,t1,t2); y=rows(s,t2); live=[pos[int(i)] for i in y['id'] if int(i) in pos]; sl=[p for i,p in pos.items() if i in sleeping]
    return x,use,A[live].sum(0),A[sl].sum(0),pos,A,y
CTL={'M':lambda x:M(x['cls'])&(x['place']<4),'13':lambda x:((x['cls']&15)==13)&(x['place']<4),'P':lambda x:((x['cls']&1)>0)&~K(x['cls'])&(x['place']<4)}
def null(d,T,who='K',cn='M'):
    B,F,s=load(d); bt=B
    sel={'K':lambda x:K(x['cls'])&(x['place']<4),'S':lambda x:(x['flag']&1)>0}[who]
    ctl=CTL[cn]
    for t1,t2 in zip(T[:-1],T[1:]):
        x,use,D,Z,pos,A,y=pairs(B,F,s,t1,t2,sel,ctl); n=len(use)
        if n<5: continue
        r=D[0]/n; c=D[1:]/n; rz=Z[0]/n; cz=Z[1:]/n
        # whole cells drawn again, group minus mean of the like bodies
        cells=np.array([x['cell'][i] for i,_ in use]); u=np.unique(cells)
        print(f"{t1}-{t2} {who} against {cn}: {n} of {sel(x).sum()} bodies with like bodies in the same cell ({len(u)} cells) | alive offspring and self per body {r:.3f}, like bodies {c.mean():.3f} (sd of draws {c.std():.3f}), share of draws as low {np.mean(c<=r):.4f} | asleep as spores {rz:.3f} against {cz.mean():.3f}")
def size(d,back=6144,win=4096,lo=100,hi=600):
    "Families of one body: size now against size one window later, all bodies alike"
    B,F,s=load(d); T=np.unique(s['tick'][(s['flag']&8)>0]); out=[]
    birth=B[np.argsort(B['tick'],kind='stable')]
    for t0 in range(14336,int(T.max())-back-win+1,2048):
        x=rows(s,t0); W={int(i):{int(i):1.} for i in x['id']}
        for i in np.flatnonzero((birth['tick']>t0)&(birth['tick']<=t0+back+win)):
            a=W.get(int(birth['pa'][i]),{}); 
            if birth['pb'][i]:
                b=W.get(int(birth['pb'][i]),{}); v=collections.defaultdict(float)
                for k,q in a.items(): v[k]+=.5*q
                for k,q in b.items(): v[k]+=.5*q
                a={k:q for k,q in v.items() if q>.03}
            W[int(birth['child'][i])]=a
        def sizes(t):
            z=collections.Counter()
            for i in rows(s,t)['id']:
                for k,q in W.get(int(i),{}).items(): z[k]+=q
            return z
        p,q=sizes(t0+back),sizes(t0+back+win)
        out+= [(t0+back,k,v,q.get(k,0.)) for k,v in p.items() if lo<=v<=hi]
    o=pd.DataFrame(out,columns='t fam n1 n2'.split()); o['r']=o.n2/o.n1
    print(f"families of one ancestor {back} ticks earlier, {lo} to {hi} living: {len(o)} (family,window) pairs, {o.fam.nunique()} families; size after {win} ticks / before: percentiles 2.5 10 25 50 75 90 97.5 =",np.round(np.percentile(o.r,[2.5,10,25,50,75,90,97.5]),2),'share that falls to 0.2 or less: %.3f, to 0.3: %.3f'%((o.r<=.2).mean(),(o.r<=.3).mean()))
    print(o.groupby('t').r.describe().round(2).to_string())
def cells(d,T,top=14):
    "Where they lived: loss of cells against loss within cells"
    B,F,s=load(d); E=env(d); P=pd.read_csv(d.rstrip('/').rsplit('/',1)[0]+'/cells.tsv',sep='\t',header=None,names='c lat lon nb'.split())
    n={t:np.bincount(rows(s,t)['cell'],minlength=2562) for t in T}; k={t:np.bincount(rows(s,t)['cell'][K(rows(s,t)['cls'])],minlength=2562) for t in T}; st={t:np.bincount(rows(s,t)['cell'][(rows(s,t)['flag']&1)>0],minlength=2562) for t in T}
    for t1,t2 in zip(T[:-1],T[1:]):
        p1=k[t1]/np.maximum(n[t1],1); p2=k[t2]/np.maximum(n[t2],1); print(f"{t1}-{t2}: change of bodies with all parts {k[t2].sum()-k[t1].sum()} = {((n[t2]-n[t1])*p1).sum():.1f} because the cells hold more or fewer bodies {((p2-p1)*n[t2]).sum():.1f} because of their share within cells")
    tot=sum(k.values()); C=np.argsort(-tot)[:top]
    for c in C:
        print(f"cell {c} lat {P.lat[c]:.0f}: "+' | '.join(f"{t//1024}k all {n[t][c]} parts {k[t][c]} str {st[t][c]} T {E['temp'][(E['tick']==t)&(E['cell']==c)][0]-273.15:.1f} L {E['par'][(E['tick']==t)&(E['cell']==c)][0]:.2f} np {E['np'][(E['tick']==t)&(E['cell']==c)][0]:.2f}" for t in T))
if __name__=='__main__':
    m,d=sys.argv[1:3]
    if m=='null': null(d,[int(x) for x in sys.argv[5:]],sys.argv[3],sys.argv[4])
    elif m=='size': size(d,*[int(x) for x in sys.argv[3:]])
    elif m=='cells': cells(d,[int(x) for x in sys.argv[3:]])
