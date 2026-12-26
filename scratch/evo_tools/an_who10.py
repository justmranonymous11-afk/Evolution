# A group against its silent sisters: bodies that carry the same drive and muscle (or the same drive and nerve) and lack the one part that the founder gained.
import sys,numpy as np,collections
from an_who import *
from an_who2 import K,M,load
from an_who3 import rows
from an_who6 import descend
rng=np.random.default_rng(5)
def main(d,f,T):
    B,F,s=load(d); at={int(c):i for i,c in enumerate(B['child'])}; r=B[at[f]]; c=r['c']; fam,_,_=lineage(B,K); j=int(np.argmax(np.abs(c['w0'])))
    lack='muscle' if (r['a']['cls']&2)==0 else 'nerve'; print(f"founder {f} tick {r['tick']}: gained {lack}; strongest weight {j} = {c['w0'][j]:.2f}")
    def like(i):
        k=at.get(i); 
        if k is None: return False
        g=B[k]['c']; ok=(g['cls']&15)==(15&~(2 if lack=='muscle' else 4)) and abs(g['w0'][j]-c['w0'][j])<.25*abs(c['w0'][j]) and abs(int(g['nodes'])-int(c['nodes']))<=2
        return ok and (lack=='muscle' or g['muscle']>.5*c['muscle']) and (lack=='nerve' or g['neural']>.5*c['neural'])
    for t in sorted(set(T)):
        x=rows(s,t); L=np.array([like(int(i)) for i in x['id']]); G=np.array([fam.get(int(i),-1)==f for i in x['id']]); print(f"  tick {t}: group {G.sum()} silent sisters {L.sum()} in {len(np.unique(x['cell'][L]))} cells, of them in the cells of the group {np.isin(x['cell'][L],np.unique(x['cell'][G])).sum()}")
    for t1,t2 in zip(T[:-1],T[1:]):
        x,w=descend(B,s,t1,t2); L=np.array([like(int(i)) for i in x['id']]); G=np.array([fam.get(int(i),-1)==f for i in x['id']]); O=(x['nodes']>=3)&(x['place']<4)&~G
        for n,Q in (('silent sisters',L),('grown bodies',O&~L)):
            cs=np.intersect1d(np.unique(x['cell'][G]),np.unique(x['cell'][Q])); 
            if not len(cs): print(f"  {t1}-{t2} against {n}: no shared cell"); continue
            a=np.array([w[G&(x['cell']==q)].sum() for q in cs]); na=np.array([(G&(x['cell']==q)).sum() for q in cs]); b=np.array([w[Q&(x['cell']==q)].mean() for q in cs])
            R=[(lambda k:((a[k]-na[k]*b[k]).sum()/na[k].sum()))(rng.integers(0,len(cs),len(cs))) for _ in range(2000)]
            dr=[sum(rng.choice(w[Q&(x['cell']==q)],n_).sum() for q,n_ in zip(cs,na))/na.sum() for _ in range(1000)]
            print(f"  {t1}-{t2} against {n}: {na.sum()} of {G.sum()} bodies in {len(cs)} shared cells | descendants per body {a.sum()/na.sum():.2f} against {(na*b).sum()/na.sum():.2f}, difference {(a-na*b).sum()/na.sum():+.2f} ({np.percentile(R,2.5):+.2f}..{np.percentile(R,97.5):+.2f} by cells) | equal chance as low {np.mean(np.array(dr)<=a.sum()/na.sum()):.3f}, as high {np.mean(np.array(dr)>=a.sum()/na.sum()):.3f}")
main(sys.argv[1],int(sys.argv[2]),[int(q) for q in sys.argv[3:]])
