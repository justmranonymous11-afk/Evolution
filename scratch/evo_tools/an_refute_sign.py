# Share of plans whose steering sign changes with weight, by plan, by family, by the engine's own sign. Reads 'wave_refute turn'.
import sys; sys.path.insert(0,'/tmp/claude-0/s/649938565476/scratchpad/wt/wave/scratch/evo_tools')
from an_refute import *
for f in sys.argv[1:]:
    d=pd.read_csv(f,sep='\t'); d['c']=1000*(d.to1-d.away1); a=d[d.g==0].set_index('id'); b=d[d.g>0].set_index('id'); k=pd.Series(fam(a.kin),index=a.index)
    s=lambda x:np.sign(np.where(x.abs()>1,x,0)); q=(s(a.c)!=0)&(s(b.c)!=0)
    # families: a family counts as one, by the share of its plans
    fa=pd.DataFrame(dict(k=k[q],flip=(s(a.c)!=s(b.c))[q],wa=(s(b.c)<0)[q],w0=(s(a.c)<0)[q])).groupby('k').mean()
    print(f"{f}: plans {len(a)} families {k.nunique()} dens {a.dens.median():.0f} | away without weight {(s(a.c)<0).sum()} of {(s(a.c)!=0).sum()}, with weight {(s(b.c)<0).sum()} of {(s(b.c)!=0).sum()} | sign changes in {(s(a.c)!=s(b.c))[q].mean():.2f}; mean over {len(fa)} families: change {fa.flip.mean():.2f} (se {fa.flip.std()/len(fa)**.5:.2f}), away with weight {fa.wa.mean():.2f}, without {fa.w0.mean():.2f}")
    for sg in (1,-1):
        z=(a.probe_sign==sg)&q; print(f"    engine's probe sign {sg:+d}: plans {z.sum()}, away without weight {(s(a.c)<0)[z].sum()}, with weight {(s(b.c)<0)[z].sum()}")
    st=(a.muscle>=.08)&(a.nodes>=4); z=st&q; print(f"    muscle 0.08 and 4 parts (could be in the gate's group): away with weight {(s(b.c)<0)[z].sum()} of {z.sum()}, without {(s(a.c)<0)[z].sum()}; path mm without {1000*a.path[st].median():.0f} with {1000*b.path[st].median():.0f}")
