# Own reading of the pay tables: B's runs (income, life, young) one by one.
import pandas as pd,numpy as np
P='/tmp/claude-0/s/649938565476/scratchpad/evo_r1/wave/pay/'
def one(names,t,sel):
    r=[]
    for n in names:
        s=pd.read_csv(P+n+'.start',sep='\t').set_index('id'); d=pd.read_csv(P+n+'.tsv',sep='\t'); d=d[d.t==t]
        d=d[d.id.isin(s.index[sel(s)])]
        g=d.groupby('kind'); 
        q=pd.DataFrame(dict(n=g.size(),income=g.fixed.mean()+g.ing.mean(),life=g.ticks.mean(),rate=1000*(g.fixed.sum()+g.ing.sum())/g.ticks.sum(),burnt=1000*g.ox.sum()/g.ticks.sum(),young=g.births.mean(),alive=g.alive.mean(),par=g.par.mean(),depth=g.depth.mean())); q['run']=n; r.append(q.reset_index())
    return pd.concat(r)
st=lambda s:(s.stroker==1)&(s.anch==0)&(s.w00.abs()>.3)&(s.neural>.1)
for names,t in ((['B40a'],512),(['B40a'],2048),(['BX1','BX2','BX3','BX4'],1024),(['B38','B382','B383','B384'],1024)):
    q=one(names,t,st); m=q.pivot(index='run',columns='kind'); print(names,t,'bodies per run',q[q.kind=='paid'].n.values)
    for c in ('income','life','rate','burnt','young','alive','par','depth'):
        x=m[c]; d=x.paid-x.none; print(f'   {c:8s} paid {x.paid.mean():.3f} none {x.none.mean():.3f} diff {d.mean():+.3f}'+(f' se {d.std()/len(d)**.5:.3f}' if len(d)>1 else ''), 'per run',d.round(3).tolist())
