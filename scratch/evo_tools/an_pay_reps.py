import sys,numpy as np,pandas as pd,glob
# crossing test repeated on other courses of chance: mean over the runs, se between the runs. reps.py A B PREFIX...
a,b,ps=sys.argv[1],sys.argv[2],sys.argv[3:]
import os
T={}
for p in ps:
    s=pd.read_csv(p+'.start',sep='\t').set_index('id'); d=pd.read_csv(p+'.tsv',sep='\t'); d['inc']=d.fixed+d.ing; d['net']=d.inc-d.ox; d['F']=d.alive+d.desc
    q=s.index[(s.stroker==1)&(s.anch==0)&(s.nodes==7)] if 'B' in p else s.index[(s.stroker==1)&(s.anch==0)]
    for t in sorted(d.t.unique()):
        X={k:g.set_index('id').reindex(q) for k,g in d[d.t==t].groupby('kind')}
        for c in ('inc','ox','net','births','alive','F','par','depth','crowd'): T.setdefault((t,c),[]).append((X[a][c].mean(),X[b][c].mean(),len(q)))
for (t,c),v in T.items():
    v=np.array(v); x=v[:,0]-v[:,1]; n=len(x); se=x.std(ddof=1)/np.sqrt(n) if n>1 else np.nan
    print('%5d %-7s %s %.3f %s %.3f diff %+.3f (se %.3f, runs %d) %+.1f%%  each: %s'%(t,c,a,v[:,0].mean(),b,v[:,1].mean(),x.mean(),se,n,100*x.mean()/abs(v[:,1].mean()),' '.join('%+.2f'%y for y in x)))
