# Own reading of the pay tables: A and C, strokes against none, muscle just over against just under 0.02.
exec(open('/tmp/claude-0/s/649938565476/scratchpad/evo_r1/wave/refute/q6.py').read().split("for names,t in")[0])
import glob,os
al=lambda s:(s.stroker==1)
for n in ('A25','A28','C14','C20','MA25'):
    fs=[f for f in sorted(glob.glob(P+n+'*.start'))]
    for f in fs:
        nm=os.path.basename(f)[:-6]; d=pd.read_csv(P+nm+'.tsv',sep='\t'); s=pd.read_csv(f,sep='\t').set_index('id'); print(nm,'kinds',d.kind.unique(),'t',d.t.unique(),'strokers',int((s.stroker==1).sum()))
        t=d.t.max(); d=d[(d.t==t)&d.id.isin(s.index[s.stroker==1])].copy(); d['inc']=d.fixed+d.ing; d['cell']=d.id.map(s.cell) if 'cell' in s else 0
        p=d.pivot_table(index='id',columns='kind',values='inc'); c=d.groupby('id').cell.first(); base=p.columns[-1]
        ref='none' if 'none' in p else p.columns[0]
        for k in p.columns:
            if k==ref: continue
            z=(p[k]-p[ref]).dropna(); g=c[z.index]; gs=z.groupby(g).agg(['sum','size']); m=len(gs); rng=np.random.default_rng(3); b=[(lambda q:gs['sum'].values[q].sum()/gs['size'].values[q].sum())(rng.integers(0,m,m)) for _ in range(1000)]
            print(f'   {k} - {ref}, t {t}: n {len(z)} cells {m} income {z.mean():+.2f} (se {np.std(b):.2f}) of {p[ref].mean():.1f} = {100*z.mean()/p[ref].mean():+.1f} % (se {100*np.std(b)/p[ref].mean():.1f})')
