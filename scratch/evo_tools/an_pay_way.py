import sys,numpy as np,pandas as pd
# wave_pay replay table: which part of the way of the swimmers earned it. an_pay_way.py FILE...   standard error: whole cells drawn again
rng=np.random.default_rng(1)
for f in sys.argv[1:]:
    d=pd.read_csv(f,sep='\t'); d['inc']=d.fixed+d.ing
    for t in [x for x in (256,512,1024,2048) if x in set(d.t)]:
        X={a:g.set_index('id') for a,g in d[d.t==t].groupby('arm',sort=False)}; n=X['none']; c=n.cell.values; u=np.unique(c)
        print('##',f,'ticks',t,'bodies',len(n),'cells',len(u),'income without strokes %.2f'%n.inc.mean())
        def show(name,v,b):
            P=[v[c==i] for i in u]; r=[]
            for _ in range(1500): q=[P[i] for i in rng.integers(0,len(u),len(u))]; r.append(np.concatenate(q).mean())
            print('   %-46s %+7.3f (se %.3f) %+6.1f%%'%(name,v.mean(),np.std(r),100*v.mean()/b))
        for a in X: print('   %-5s income %.2f burnt %.2f young %.3f alive %.2f light %.4f depth %.3f factor %.4f put %.2f mm per tick'%(a,X[a].inc.mean(),X[a].ox.mean(),X[a].births.mean(),X[a].alive.mean(),X[a].par.mean(),X[a].depth.mean(),X[a].rel.mean(),X[a].off.mean()))
        i=lambda a:X[a].loc[n.index].inc.values.astype(float); b=n.inc.mean()
        for name,v in (('strokes without price (free - none)',i('free')-i('none')),('height only (z - none)',i('z')-i('none')),('place in the cell only (xy - none)',i('xy')-i('none')),('whole way (xyz - none)',i('xyz')-i('none')),('what the way does not explain (free - xyz)',i('free')-i('xyz'))): show(name,v,b)
