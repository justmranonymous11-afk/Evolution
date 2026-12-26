# How far the living are from stroking: bodies that lack one part, and how often a birth supplies it.
import sys,numpy as np,collections
from an_who import *
from an_who2 import K,M,load
from an_who3 import rows
NM={7:'drive',11:'nerve',13:'muscle',14:'three parts'}
def main(d,T):
    B,F,s=load(d)
    for t in T:
        x=rows(s,t); c=collections.Counter((x['cls']&15).tolist()); print(t,'bodies',len(x),'all four',c[15],'| lack only:',{n:c[k] for k,n in NM.items()},'| lack two or more',len(x)-c[15]-sum(c[k] for k in NM))
    m=(B['tick']>T[0])&(B['tick']<=T[-1]); a=B['a']['cls']&15; b=np.where(B['pb']>0,B['b']['cls']&15,a); c=B['c']['cls']&15; mu=B['kind']>0
    print(f"births {m.sum()}, mutated {(m&mu).sum()/m.sum():.3f}, two parents {(m&(B['pb']>0)).sum()/m.sum():.3f}")
    for k,n in NM.items():
        q=m&(a==k)&(b==k); w=q&(c==15); print(f"  both parents lack only {n}: births {q.sum()}, child has all four {w.sum()} = {100*w.sum()/max(q.sum(),1):.3f} % +- {100*w.sum()**.5/max(q.sum(),1):.3f}; by kind of mutation {dict(collections.Counter(KIND[i] for i in B['kind'][w]))}")
    q=m&(a!=15)&(b!=15)&(a!=b); w=q&(c==15); print(f"  two parents of different kind, neither has all: births {q.sum()}, child has all four {w.sum()} = {100*w.sum()/max(q.sum(),1):.3f} %")
    q=m&(a==15)&(b==15); w=q&(c!=15); print(f"  all parents have all four: births {q.sum()}, child lost it {w.sum()} = {100*w.sum()/max(q.sum(),1):.2f} % +- {100*w.sum()**.5/max(q.sum(),1):.2f}; what was lost {dict(collections.Counter(NM.get(int(i),'several') for i in c[w]))}; by {dict(collections.Counter(KIND[i] for i in B['kind'][w]))}; of mutated children {100*(w&mu).sum()/max((q&mu).sum(),1):.1f} %")
    # how well do the new ones do
    fam,org,_=lineage(B,K); size=collections.Counter(fam.values()); o=[size[f] for f in org if B['tick'][org[f]]<=T[-1]-4096]
    print(f"  {len(o)} origins older than 4,096 ticks: members ever, median {np.median(o):.0f}; 1 body {np.mean(np.array(o)==1):.2f}; 10 or more {np.mean(np.array(o)>=10):.2f}; 50 or more {np.sum(np.array(o)>=50)}; 500 or more {np.sum(np.array(o)>=500)}")
main(sys.argv[1],[int(q) for q in sys.argv[2:]])
