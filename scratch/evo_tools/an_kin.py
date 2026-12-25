import sys,pandas as pd,numpy as np
x=sys.argv[1]
L=pd.read_csv(f'out/{x}L.life.tsv',sep='\t').set_index('id'); B=pd.read_csv(f'out/{x}L.births.tsv',sep='\t').set_index('child')
if 'pa' in L.columns: L=L.drop(columns=[c for c in ('pa','pb') if c in L.columns])
g=(L.gut>=.06)&(L.muscle>=.04)&(L.neural>1e-4); L['g']=g
P=L[L.fate==15].join(B[['pa','pb']]); K=P[P.pa.notna()]
pr=lambda a: bool(L.g.get(a,False))
pp=[pr(a) or (b>0 and pr(b)) for a,b in zip(K.pa,K.pb)]
same=[(L.cell.get(a,-1)==c) for a,c in zip(K.pa,K.cell)]; al=[L['last'].get(a,0)+8>=t for a,t in zip(K.pa,K['last'])]
print(x,'eaten',len(P),'born in run',len(K),'parent has predator genotype',sum(pp),'and same cell, alive',sum(a and b and c for a,b,c in zip(pp,same,al)))
pred=L[g]; so=0;o=0
for i,r in K.iterrows():
    q=pred[(pred.cell==r.cell)&(pred['first']<=r['last'])&(pred['last']>=r['last']-8)&(pred.index!=i)&(pred.births>0)]
    o+=len(q)>0; so+=(len(q)==1 and q.index[0]==r.pa)
print(' a breeding predator in cell',o,'; the parent is the only one',so)
print(' ticks from birth to eaten',np.percentile(K['last']-K.birth,[10,25,50,75,90]))
C=B.join(L[['fate','cell','g']]); C['pp']=C.pa.isin(pred.index); C['same']=[c==L.cell.get(a,-1) for a,c in zip(C.pa,C.cell)]
for k,q in C.groupby('pp'): print('  births, predator parent' if k else '  births, other parent',len(q),'fates',q.fate.value_counts(normalize=True).round(3).to_dict(),'eaten same cell %.3f (%d) other cell %.3f (%d)'%((q[q.same].fate==15).mean(),q.same.sum(),(q[~q.same].fate==15).mean(),(~q.same).sum()))
print('  prey without predator genotype',int((~P.g).sum()))
