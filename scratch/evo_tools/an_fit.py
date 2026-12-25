# Realised growth of a genotype class over a ledger window: share of all births' ancestry and of survivors.
import sys,numpy as np,pandas as pd
x,w=sys.argv[1],sys.argv[2]
L=pd.read_csv(f'out/{x}L.life.tsv',sep='\t').set_index('id'); B=pd.read_csv(f'out/{x}L.births.tsv',sep='\t'); C=pd.read_csv(f'out/{w}.cens.tsv',sep='\t').set_index('id'); t0=L['first'].min(); T=L['last'].max()-t0
par={int(c):(int(a),int(b)) for c,a,b in zip(B.child,B.pa,B.pb)}; res=L.index[L['first']==t0]; cls=pd.Series('other',index=res)
v=C.v.reindex(res).fillna(0); fv=C.fv.reindex(res).fillna(0); m=C.muscle.reindex(res); n=C.neural.reindex(res)
cls[(m>.02)&(n<=1e-4)]='muscle, no nerve'; cls[(v>.05)]='swims'; cls[(v<=.05)&(n>1e-4)]='nerve, no swim'
base=cls.to_dict(); memo={}
def anc(i):
    if i in base: return {base[i]:1.}
    if i in memo: return memo[i]
    if i not in par: return {'bank':1.}
    a,b=par[i]; r={}
    for p,q in ([(a,.5),(b,.5)] if b else [(a,1.)]):
        for k,y in anc(p).items(): r[k]=r.get(k,0)+q*y
    memo[i]=r; return r
al=L.index[L.fate==0]; e={}
for i in al:
    for k,y in anc(i).items(): e[k]=e.get(k,0)+y
G=1975 if x.startswith('Z28') else 2186
for k in sorted(set(cls)):
    q=L.loc[res[cls==k]]; n0=len(q); s0=n0/len(res); s1=e.get(k,0)/sum(e.values()); f=q.fate.value_counts(normalize=True).round(3).to_dict()
    rs=q.weight; cells=q.cell.nunique()
    lg=np.log(max(s1,1e-6)/(1-s1))-np.log(s0/(1-s0)) if s0<1 else 0
    print(f"{x} {k}: n {n0} cells {cells} -> descendants {e.get(k,0):.0f}; share {s0:.4f}->{s1:.4f}; s per generation {lg/T*G:+.3f}; births/resident {rs.mean():.2f}+-{rs.std()/n0**.5:.2f} max {rs.max():.0f}; resident life after start {(q['last']-q['first']).mean():.0f}; fates {f}")
print(x,'bank',e.get('bank',0),'predation deaths by class',cls.reindex(L.index[L.fate==15]).value_counts(dropna=False).to_dict())
N=L.loc[al]; print('end: muscle>.02 %.4f nerve %.4f both %.4f'%((N.muscle>.02).mean(),(N.neural>1e-4).mean(),((N.muscle>.02)&(N.neural>1e-4)).mean()),'start',(m>.02).mean(),(n>1e-4).mean())
