import sys,pandas as pd,numpy as np
for x in sys.argv[1:]:
    D=pd.read_csv(f'out/{x}.mut.tsv',sep='\t')
    for grp in 'rs':
        G=D[D.grp==grp]
        if not len(G): continue
        P=G[G.k<0].set_index('p'); K=G[G.k>=0].copy(); print('==',x,grp,'parents',len(P),'children',len(K))
        for c in ('muscle','neural','w0','v','fv','nodes','gut','photo'): K['p_'+c]=K.p.map(P[c])
        th={'muscle':.02,'neural':1e-4,'w0':1e-3}
        for c,t in th.items():
            off=K[K['p_'+c]<=t]; on=K[K['p_'+c]>t]
            a=(off[c]>t); b=(on[c]<=t)
            print(f'  {c}: parents off {(P[c]<=t).sum()} on {(P[c]>t).sum()}; gain {a.sum()}/{len(off)}={a.mean():.4f}; loss {b.sum()}/{len(on)}={b.mean() if len(on) else 0:.4f}; when on: up {(on[c]>on["p_"+c]*1.01).mean():.3f} down {(on[c]<on["p_"+c]*.99).mean():.3f} mean change {(on[c]-on["p_"+c]).mean():+.4f} rel {((on[c]-on["p_"+c])/on["p_"+c]).mean():+.3f} median parent {on["p_"+c].median():.3f}')
        S=K[K.p_v>.05]; 
        if len(S): 
            r=S.v/S.p_v; print(f'  swim parents {S.p.nunique()} median parent v {P.v[P.v>.05].median():.3f}: child v up>10% {(r>1.1).mean():.3f} same {((r<=1.1)&(r>=.9)).mean():.3f} down>10% {(r<.9).mean():.3f} below 10% of parent {(r<.1).mean():.3f} mean ratio {r.mean():.3f}; child v>3 {(S.v>3).mean():.4f}, best {S.v.max():.2f}')
            print('   by kind (share, down>10%, up>10%, lost):',{k:(round(len(q)/len(S),3),round((q.v/q.p_v<.9).mean(),2),round((q.v/q.p_v>1.1).mean(),2),round((q.v/q.p_v<.1).mean(),2)) for k,q in S.groupby('kind')})
        N=K[K.p_v<=.05]; 
        if len(N): print(f'  non-swim parents {N.p.nunique()}: child v>.05 {(N.v>.05).sum()}/{len(N)}; >1 {(N.v>1).sum()}; >3 {(N.v>3).sum()}; fv>3 parents {(N.p_fv>3).mean():.3f} children {(N.fv>3).mean():.3f}')
        print('  kinds',K.kind.value_counts(normalize=True).round(3).to_dict())
