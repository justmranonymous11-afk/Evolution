import sys, numpy as np, pandas as pd
UJ=150000.
for f in sys.argv[1:]:
    d=pd.read_csv(f,sep='\t'); T=d['count'].iloc[0]
    d['net']=d.fixed-d.paid/UJ; d['all']=d.fixed+d.ing-d.ox
    a=d[d.driven==1].set_index('id'); b=d[d.driven==0].set_index('id'); j=a.join(b,rsuffix='_u',how='inner'); j=j[(j.dry==0)&(j.dry_u==0)]
    # driven in one run, untouched in the other: every body is its own control
    j['cls']=np.select([(j.surff_u>.8),(j.bedf_u>.95)&(j.anchf_u<.5),j.anchf_u>.5],['surface','bed','anchored'],'mid')
    j['pre']=np.select([j.surf0==1,(j.bed0==1)&(j.anch0==0),j.anch0==1],['surface','bed','anchored'],'mid')
    print(f,'bodies',len(j))
    rng=np.random.default_rng(7)
    def ratio(x,num,den,n=500):
        g=x.groupby('cell')[[num,den]].sum().values
        q=[]; 
        for _ in range(n):
            s=g[rng.integers(0,len(g),len(g))].sum(0); q.append(s[0]/s[1])
        t=g.sum(0); return 100*(t[0]/t[1]-1),100*np.std(q)
    for how in ('cls','pre'):
        for c in ('surface','bed'):
            x=j[j[how]==c]
            y=x[(x.ticks>=.94*T)&(x.ticks_u>=.94*T)]
            if len(y)<20: print(how,c,len(y),'few'); continue
            r=ratio(y,'net','net_u'); g=ratio(y,'fixed','fixed_u'); z=ratio(x,'net','net_u')
            h0,h1=y[y.cell%2==0],y[y.cell%2==1]
            print(f"{'untreated share' if how=='cls' else 'place at start '} {c:8s} n {len(y):5d} speed {1e3*y.speed_eng_u.median():.2f}->{1e3*y.speed_eng.median():.2f} mm/s | gross {g[0]:+.1f} se {g[1]:.1f} | NET {r[0]:+.1f} se {r[1]:.1f} | all bodies incl. dead n {len(x)} {z[0]:+.1f} se {z[1]:.1f} | whole budget (fixed+food-burnt)/body {y['all'].mean():.1f} vs {y['all_u'].mean():.1f}, strokes {y.paid.mean()/UJ:.1f} of {y.fixed.mean():.1f} | alive {(x.ticks>=T).mean():.2f} vs {(x.ticks_u>=T).mean():.2f} | young {x.births.sum()} vs {x.births_u.sum()}")
            print('      factor: engine %.4f  own %.4f | average then limit %.4f | memory kept while anchored %.4f ; rest %.4f ; over-limit ticks %.4f young-entry ticks %.4f resets %d'%tuple([y[k].mean() for k in('rel_eng','rel0','rel1','rel2')]+[y.rel_eng_u.mean(),(y.over/y.ticks).mean(),(y.youngn/y.ticks).mean(),y.resets.sum()]))
