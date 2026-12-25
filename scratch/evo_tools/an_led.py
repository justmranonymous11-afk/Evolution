import sys,numpy as np,pandas as pd
for x in sys.argv[1:]:
    L=pd.read_csv(f'out/{x}L.life.tsv',sep='\t'); B=pd.read_csv(f'out/{x}L.births.tsv',sep='\t'); S=pd.read_csv(f'out/{x}L.steps.tsv',sep='\t')
    M=pd.read_csv(f'out/{x}L.marks.tsv',sep='\t',header=None)
    t0,t1=M[0].iloc[0],S.tick.max(); T=t1-t0
    print('==',x,t0,t1,'steps',len(S),'cand/step',S.cand.mean(),'births/step',S.births.mean(),'denied/step',S.denied.mean(),'cells with births/step',S.cells_births.mean(),'cells with cand',S.cells_cand.mean())
    print(' fates',L.fate.value_counts().to_dict(),'(0 alive,2 spore,10 ATP,16 virus? 17 senescence)','woken from bank',int(((L['first']>t0)&(L.woke==1)).sum()))
    L=L.set_index('id')
    # parent age at birth
    pa=B.pa.map(L.birth); ages=(B.tick-pa).dropna(); pb=B[B.pb!=0]; ageb=(pb.tick-pb.pb.map(L.birth)).dropna()
    a=np.concatenate([ages,ageb]); a=a[a<8000]; print(' sexual share',len(pb)/len(B),' parent age at birth: mean %.0f median %.0f'%(a.mean(),np.median(a)))
    # time to first maturity for newborn in window
    N=L[(L.birth>t0)&(L['first']==L.birth)|((L.birth>t0)&(L.woke==0))]; mt=(N.fmature-N.birth)[N.fmature>0]; print(' newborn in run',len(N),'reached maturity',len(mt),'time to maturity q10/50/90',np.percentile(mt,[10,50,90]) if len(mt) else None)
    k=[1 if c>0 else 0 for c in N.births]; print(' newborn that bred',sum(k))
    A=L[L['first']==t0]; dur=(A['last']-A['first']).clip(lower=8)
    print(' residents: bred share',(A.births>0).mean(),'births per resident',A.weight.mean(),'var',A.weight.var(),' mature at some time',((A.denied>0)|(A.births>0)).mean(),'bred among those',(A.births>0)[(A.denied>0)|(A.births>0)].mean())
    # cell share of births
    cells=B.groupby('cell_a').size().sort_values(ascending=False); occ=A.groupby('cell').size()
    print(' occupied cells',len(occ),'cells with any birth',len(cells),'top 10% of occupied cells hold births share',cells.iloc[:len(occ)//10].sum()/len(B), 'pop share of cells without a birth in run',occ[~occ.index.isin(cells.index)].sum()/occ.sum())
    # variance of births explained by cell
    g=A.groupby('cell').weight; ssb=(g.count()*(g.mean()-A.weight.mean())**2).sum(); sst=((A.weight-A.weight.mean())**2).sum(); print(' share of variance in births explained by cell %.3f (dof share %.3f)'%(ssb/sst,len(occ)/len(A)))
    # markers
    p0=M.iloc[0,2:].astype(float)/M.iloc[0,1]
    for i in range(1,len(M)):
        p=M.iloc[i,2:].astype(float)/M.iloc[i,1]; F=(((p-p0)**2)/(p0*(1-p0))).mean(); print('  marker F after %d ticks: %.5f -> Ne per 1000 ticks %.0f'%(M[0][i]-t0,F,-(M[0][i]-t0)/1000/np.log(1-F)))
    # trait selection: births + spore as outcomes
    A=A.copy(); A['m']=(A.muscle>.02).astype(int); A['n']=(A.neural>1e-4).astype(int); A['g']=(A.gut>.02).astype(int)
    for c in ('m','n','g','anch'):
        for v in (0,1):
            q=A[A[c]==v]; 
            if len(q): print(f'  {c}={v} n {len(q)} births/resident {q.weight.mean():.3f} se {q.weight.std()/len(q)**.5:.3f}; died {(q.fate>=10).mean():.3f} spore {(q.fate==2).mean():.3f} alive {(q.fate==0).mean():.3f}; mature share {((q.denied>0)|(q.births>0)).mean():.3f}')
    # within-cell regression for traits
    X=A[['photo','gut','muscle','neural','gnodes']]; W=A.weight
    Xd=X-X.groupby(A.cell).transform('mean'); Wd=W-W.groupby(A.cell).transform('mean'); b,res,_,_=np.linalg.lstsq(Xd.values/ (X.std().values+1e-12),Wd.values,rcond=None); se=np.sqrt(((Wd.values-Xd.values/(X.std().values+1e-12)@b)**2).sum()/(len(W)-len(occ)-5)*np.diag(np.linalg.pinv((Xd.values/(X.std().values+1e-12)).T@(Xd.values/(X.std().values+1e-12)))))
    print('  within-cell births change per 1 sd:',{c:(round(float(q),3),round(float(s),3)) for c,q,s in zip(X.columns,b,se)},'mean',round(W.mean(),3))
    n=len(L); 
    F0=A[(A.muscle>.02)&(A.neural>1e-4)]; print('  muscle+nerve residents',len(F0),'births',F0.weight.sum(),'fates',F0.fate.value_counts().to_dict(),'denied total',F0.denied.sum(),'age at start',(t0-F0.birth).describe()[['min','50%','max']].tolist())
