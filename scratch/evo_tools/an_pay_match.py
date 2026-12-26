import sys,numpy as np,pandas as pd
# strokers whose strokes are stopped (none) against bodies with muscle over 0.02 and no command: same cell, same start on bed or not, parts +-2, depth +-0.5 m. se: cells drawn again
rng=np.random.default_rng(1); T=int(sys.argv[1]); R=[]
for p in sys.argv[2:]:
    s=pd.read_csv(p+'.start',sep='\t').set_index('id'); d=pd.read_csv(p+'.tsv',sep='\t'); d=d[(d.t==T)&(d.kind=='none')].set_index('id'); d['inc']=d.fixed+d.ing; d['net']=d.inc-d.ox; d['F']=d.alive+d.desc
    f=(s.anch==0)&(s.land==0)&(s.nodes>1); S=s[(s.stroker==1)&f]; M=s[(s.carrier==0)&(s.silent==0)&f&(s.muscle>.02)]; G=dict(tuple(M.groupby('cell')))
    for i,x in S.iterrows():
        m=G.get(x.cell); 
        if m is None: continue
        m=m[(m.bed==x.bed)&((m.nodes-x.nodes).abs()<=2)&((m.depth-x.depth).abs()<=.5)]
        if len(m)==0 or i not in d.index: continue
        q=d.reindex(m.index).dropna(subset=['inc'])
        if len(q)==0: continue
        R.append(dict(cell=p+str(x.cell),k=len(q),mnerve=m.neural.mean(),snerve=x.neural,mm=m.muscle.mean(),sm=x.muscle,**{c:d.at[i,c]-q[c].mean() for c in ('inc','net','births','alive','F','par','mass')},**{'b_'+c:q[c].mean() for c in ('inc','net','births','alive','F','par','mass')}))
r=pd.DataFrame(R); u=r.cell.unique(); g={c:x for c,x in r.groupby('cell')}
print(T,sys.argv[2:],'pairs',len(r),'cells',len(u),'nerve %.3f against %.3f, muscle %.3f against %.3f'%(r.snerve.mean(),r.mnerve.mean(),r.sm.mean(),r.mm.mean()))
for c in ('inc','net','births','alive','F','par','mass'):
    b=[pd.concat([g[k][c] for k in rng.choice(u,len(u))]).mean() for _ in range(500)]; print('   %-7s %+.3f (se %.3f) of %.3f'%(c,r[c].mean(),np.std(b),r['b_'+c].mean()))
