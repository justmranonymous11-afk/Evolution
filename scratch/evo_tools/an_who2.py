# Ledger of the bodies that have the four parts of a swimmer in their genes (3 parts, muscle, nerve, drive weight) against bodies in the same cells.
import sys,numpy as np,pandas as pd,collections
from an_who import *
K=lambda c:(c&15)==15          # all four parts in the genes
M=lambda c:((c&3)==3)&~K(c)    # grown body with muscle, but not all four
rng=np.random.default_rng(7)
def load(d):
    B=births(d); F=fates(d); s=dedupe(snaps(d)); return B,F,s
def bal(d,T):
    "Exact account of the number of bodies with all four parts between the ticks T."
    B,F,s=load(d); full=s[(s['flag']&8)>0]
    kc,ka=K(B['c']['cls']),K(B['a']['cls'])&(B['pa']>0); two=B['pb']>0; kb=K(B['b']['cls'])&two; kx=K(B['x']['cls'])
    sh=np.where(two,(ka+0.0+kb)/2,ka+0.0)
    print('window | start -> end | young of parents with all parts | lost by crossing | lost by mutation | new from others: crossing, mutation | deaths, by cause | into spores | out of spores | changed in life | sum check')
    for t1,t2 in zip(T[:-1],T[1:]):
        m=(B['tick']>t1)&(B['tick']<=t2); n=lambda t:K(full[full['tick']==t]['cls']).sum()
        p=m&(sh>0); q=m&(sh==0)
        f=F[(F.tick>t1)&(F.tick<=t2)]; k=K(f.cls.values.astype(int)); g=f[k&(f.fate>=10)|k&(f.fate==1)]; sp=(k&(f.fate==2)).sum(); ho=(k&(f.fate==3)).sum()
        ch=f[f.fate==4]; dc=int(K(ch.cls.values.astype(int)).sum()-K(ch.sen.values.astype(int)).sum()) if len(ch) else 0
        S=sh[p].sum(); lx=S-kx[p].sum(); lm=kx[p].sum()-kc[p].sum(); nx=kx[q].sum(); nm=kc[q].sum()-nx
        c=dict(collections.Counter(CAUSE.get(int(i),i) for i in g.fate)); d_=len(g)
        print(f"{t1}-{t2} | {n(t1)} -> {n(t2)} | {S:.1f} in {p.sum()} births | {lx:.1f} | {lm:.1f} | {nx}, {nm} | {d_} {c} | {sp} | {ho} | {dc} | {n(t1)+kc[m].sum()-d_-sp+ho+dc-n(t2)}")
def expo(s,t1,t2,sel):
    "body-ticks per (cell) between full rows, for bodies chosen by sel"
    x=s[((s['flag']&8)>0)&(s['tick']>=t1)&(s['tick']<t2)]; x=x[sel(x)]
    return np.bincount(x['cell'],minlength=2562)*512.0
def rates(d,T,ctl=lambda c:M(c)):
    """Births and ends per body and 1,000 ticks of bodies with all four parts (K) against grown-body-with-muscle bodies without all four (C) in the same cells.
    Every cell weighs as the K bodies in it. Ranges: whole cells drawn again."""
    B,F,s=load(d); two=B['pb']>0
    par=[(B['pa'],B['a']['cls'],np.where(two,.5,1.)),(B['pb'],B['b']['cls'],np.where(two,.5,0.))]
    print('T = mean age of the parent at birth')
    full=s[(s['flag']&8)>0]; born={}
    for t1,t2 in zip(T[:-1],T[1:]):
        m=(B['tick']>t1)&(B['tick']<=t2); f=F[(F.tick>t1)&(F.tick<=t2)]; fc=f.cls.values.astype(int)
        r={}
        for n,sel in (('K',K),('C',ctl)):
            e=expo(s,t1,t2,lambda x:sel(x['cls']))
            # the cell of the parent is the cell of the child or a neighbour; the child's cell is used
            b=sum(np.bincount(B['cell'][m&sel(c)&(p>0)],w[m&sel(c)&(p>0)],minlength=2562) for p,c,w in par)
            q=sel(fc); de=np.bincount(f.cell.values[q&((f.fate>=10)|(f.fate==1)).values],minlength=2562); sp=np.bincount(f.cell.values[q&(f.fate==2).values],minlength=2562); ho=np.bincount(f.cell.values[q&(f.fate==3).values],minlength=2562)
            r[n]=(e,b,de,sp,ho)
        ok=np.flatnonzero((r['K'][0]>0)&(r['C'][0]>0)); w=r['K'][0]
        def est(ix):
            o=[]
            for j in (1,2,3,4):
                k=1000*r['K'][j][ix].sum()/r['K'][0][ix].sum(); c=1000*np.sum(w[ix]*r['C'][j][ix]/r['C'][0][ix])/w[ix].sum(); o+=[k,c]
            return np.array(o)
        E=est(ok); bs=np.array([est(rng.choice(ok,len(ok))) for _ in range(1000)])
        net=lambda x:(x[...,0]-x[...,2]-x[...,4]+x[...,6])-(x[...,1]-x[...,3]-x[...,5]+x[...,7]); lo,hi=np.percentile(net(bs),[2.5,97.5])
        print(f"{t1}-{t2}: K body-ticks {w.sum():.0f}, in matched cells {w[ok].sum():.0f} ({len(ok)} cells) | young K {E[0]:.3f} C {E[1]:.3f} | deaths K {E[2]:.3f} C {E[3]:.3f} | into spores K {E[4]:.3f} C {E[5]:.3f} | out K {E[6]:.3f} C {E[7]:.3f} | net K-C {net(E):+.3f} per 1,000 ticks (95% {lo:+.3f}..{hi:+.3f})")
def fams(d,top=12):
    B,F,s=load(d); fam,org,mixed=lineage(B,K); n=collections.Counter(fam.values())
    print(f"{len(org)} times a body with all four parts was born to parents without; members {len(fam)}; young of two different families {mixed}")
    last=[]
    for o in org.values():
        b=B[o]; ca=int(b['a']['cls'])&15; cb=int(b['b']['cls'])&15 if b['pb'] else None; cx=int(b['x']['cls'])&15
        miss=15&~(ca if cb is None else (ca|cb)); last.append(('crossing' if cx==15 else 'mutation',KIND[b['kind']] if cx!=15 else '-',''.join(k for k,bit in (('parts ',1),('muscle ',2),('nerve ',4),('drive ',8)) if (15&~cx if cx!=15 else 15&~ca)&bit)))
    print('how: ',collections.Counter(last).most_common(14))
    full=s[(s['flag']&8)>0]; T=np.unique(full['tick']); 
    print('largest families: members by tick (K alive / strokers)')
    for f,c in n.most_common(top):
        b=B[org[f]]; ids=np.array([k for k,v in fam.items() if v==f]); 
        line=[]
        for t in T[T%2048==0]:
            x=full[full['tick']==t]; i=np.isin(x['id'],ids); 
            if i.sum(): line.append(f"{t//1024}k:{i.sum()}/{(x['flag'][i]&1).sum()}")
        print(f"  fam {f} born {b['tick']} cell {b['cell']} by {KIND[b['kind']]} from cls {b['a']['cls']&15}{'x%d'%(b['b']['cls']&15) if b['pb'] else ''} nerve {b['a']['neural']:.3f}>{b['c']['neural']:.3f} muscle {b['a']['muscle']:.3f}>{b['c']['muscle']:.3f} w0 {np.round(b['c']['w0'],2)} members {c} | {' '.join(line)}")
    return
if __name__=='__main__':
    d=sys.argv[2]; T=[int(x) for x in sys.argv[3:]]
    {'bal':lambda:bal(d,T),'rates':lambda:rates(d,T),'rates13':lambda:rates(d,T,lambda c:(c&15)==13),'ratesP':lambda:rates(d,T,lambda c:((c&1)>0)&~K(c)),'fams':lambda:fams(d)}[sys.argv[1]]()
