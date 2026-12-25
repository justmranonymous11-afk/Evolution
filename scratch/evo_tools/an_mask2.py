import sys,pandas as pd,numpy as np
# limits mask2 table: every start body once with free strokes and once held still. 95 % ranges resample whole cells.
rng=np.random.default_rng(1)
for f in sys.argv[1:]:
    d=pd.read_csv(f,sep='\t'); d=d[(d.nodes>1)&(d.neural>1e-4)]
    F=d[d.still==0].set_index('id'); S=d[d.still==1].set_index('id')
    ids=F.index[(F.path>0.01)].intersection(S.index)   # bodies that really stroke when free
    F,S=F.loc[ids],S.loc[ids]; c=F.cell.values; u=np.unique(c)
    print('##',f,'strokers',len(ids),'cells',len(u),'path m %.3f'%F.path.mean(),'speed cm/s %.2f'%(100*(F.path/(F.ticks/32)).median()),'paid uJ/tick %.0f'%(F.paid.sum()/F.ticks.sum()))
    if len(u)<2: continue
    for k,g in (('income',lambda x:x.fixed+x.ing),('fixed',lambda x:x.fixed),('eaten food',lambda x:x.ing),('burnt',lambda x:x.ox),('births',lambda x:x.births),('young alive at end',lambda x:x.kids_alive),('young eaten',lambda x:x.kids_eaten),('alive',lambda x:x.alive)):
        x=(g(F).astype(float)-g(S)).values; p=[x[c==i] for i in u]
        b=[np.concatenate([p[i] for i in rng.integers(0,len(u),len(u))]).mean() for _ in range(3000)]; lo,hi=np.percentile(b,[2.5,97.5])
        print('  %-18s free %8.3f still %8.3f difference %+8.3f (95%% %+.3f..%+.3f)'%(k,g(F).mean(),g(S).mean(),x.mean(),lo,hi))
