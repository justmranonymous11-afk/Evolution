import sys,numpy as np,pandas as pd
# wave_pay cross with paid,none,limp: strokes, muscle without strokes, and the rest, for the strokers of the start; and the strokers against bodies of the same
# cells that have nerve and command but no muscle (silent) or muscle but no command (mute). Different bodies: matched by cell, only cells that hold both. se: cells drawn again
rng=np.random.default_rng(1)
def ce(v,c,n=1000):
    u,j=np.unique(c,return_inverse=True); a,m=np.bincount(j,weights=v),np.bincount(j); r=[]
    for _ in range(n): k=rng.integers(0,len(u),len(u)); r.append(a[k].sum()/m[k].sum())
    return np.std(r)
for p in sys.argv[1:]:
    s=pd.read_csv(p+'.start',sep='\t').set_index('id'); d=pd.read_csv(p+'.tsv',sep='\t'); d['inc']=d.fixed+d.ing; d['net']=d.inc-d.ox; d['F']=d.alive+d.desc
    free=(s.anch==0)&(s.land==0)&(s.nodes>1); G={'strokers':(s.stroker==1)&free,'silent':(s.silent==1)&free,'mute':(s.carrier==0)&(s.silent==0)&free&(s.muscle>.02)}
    print('##',p,{k:int(v.sum()) for k,v in G.items()})
    for t in sorted(d.t.unique()):
        X={k:g.set_index('id') for k,g in d[d.t==t].groupby('kind')}
        for g,q in G.items():
            i=s.index[q]
            for a,b in ((('paid','none'),('none','limp')) if 'limp' in X else (('paid','none'),)):
                o=[]
                for c in ('inc','ox','net','births','alive','F','par','depth','bedf','anchf'):
                    x=(X[a][c]-X[b][c]).reindex(i).dropna(); o.append('%s %+.3f (%.3f) of %.2f'%(c,x.mean(),ce(x.values,s.cell[x.index].values),X[b][c].reindex(i).mean()))
                print('  t %4d %-8s %s - %s: '%(t,g,a,b)+' | '.join(o))
        base=s.index[G['strokers']]
        for g in ('silent','mute'):
            for a in [k for k in ('paid','none','limp') if k in X]:
                o=[]
                for c in ('inc','net','births','alive','F'):
                    f=X[a][c].reindex(base); m=X['none'][c].reindex(s.index[G[g]]); fc=s.cell[f.index]; mm=m.groupby(s.cell[m.index]).mean(); mn=m.groupby(s.cell[m.index]).size(); ok=fc.isin(mn.index[mn>=3])
                    x=(f[ok]-fc[ok].map(mm)).dropna(); o.append('%s %+.3f (%.3f) of %.2f'%(c,x.mean(),ce(x.values,fc[x.index].values),fc[ok].map(mm).mean()))
                print('  t %4d strokers "%s" against %s of the same cells (n %d, cells %d): '%(t,a,g,len(x),fc[x.index].nunique())+' | '.join(o))
