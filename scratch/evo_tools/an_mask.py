import sys,pandas as pd,numpy as np
# strokes suppressed in even ids: what does moving pay for the same population? start bodies with muscle and nerve
for f in sys.argv[1:]:
    d=pd.read_csv(f,sep='\t'); d=d[(d.birth<d['start'])&(d['first']<=d['start']+1)&(d.anch==0)&(d.nodes0>1)&(d.muscle>.02)&(d.neural>.003)].copy()
    d['m']=d.id%2==0; d['inc']=d.fixed+d.ing; d['net']=d.inc-d.ox; d['dead']=1-d.alive; d['v']=d.act/(d.ticks/32); d['bedf']=d.bed/d.ticks; d['ag']=(d.sen-d.sen0)/1e9
    print('#####',f,'moving',(~d.m).sum(),'held still',d.m.sum(),'speed med %.5f p90 %.5f path %.3f m paid/tick %.0f'%(d[~d.m].v.median(),d[~d.m].v.quantile(.9),d[~d.m].act.mean(),d[~d.m].paid.sum()/d[~d.m].ticks.sum()))
    for nm,x in (('all',d),('bed',d[d.bedf>.5]),('water',d[d.bedf<=.5]),('gut>.12',d[d.gut>.12]),('fast half',None)):
        if x is None: continue
        A=x[~x.m]; B=x[x.m]
        if len(A)<20: continue
        # adjust for start mass and size by weighting within classes
        o=[]
        for c in ['inc','fixed','ing','ox','net','births','denied','alive','ticks','bio']:
            K=['nodes0']; q=pd.qcut(x.bio0,4,labels=False,duplicates='drop'); z=x.assign(q=q); r=z[c].astype(float)-z.groupby(['nodes0','q'])[c].transform('mean')
            a=r[~z.m]; b=r[z.m]; o.append('%s %.3f/%.3f (%+.3f se %.3f)'%(c,A[c].mean(),B[c].mean(),a.mean()-b.mean(),(a.var()/len(a)+b.var()/len(b))**.5))
        print('  %-8s n %d/%d '%(nm,len(A),len(B))+' | '.join(o))
