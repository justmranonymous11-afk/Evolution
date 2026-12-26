# The hard towards-brain in the real sea, split by what the single body with weight does. The split was chosen after the mean had been seen.
import sys; sys.path.insert(0,'/tmp/claude-0/s/649938565476/scratchpad/wt/wave/scratch/evo_tools')
from an_refute import *
import warnings; warnings.filterwarnings('ignore')
K=lambda d:d.kin.astype(str)+'|'+d.nodes.astype(str)+'|'+d.dens.astype(str)+'|'+d.muscle.astype(str)
for tf,af in (('turnA.tsv','aimA60.tsv'),('turnB.tsv','aimB60.tsv')):
    t=pd.read_csv(tf,sep='\t'); t['key']=K(t); t['c']=1000*(t.to1-t.away1); p=t.pivot_table(index='key',columns='g',values='c')
    d=pd.read_csv(af,sep='\t'); 
    for T in sorted(d.t.unique()):
        a,b=pair(d,T,None); al=(a.n==T)&(b.n==T); a,b=a[al],b[al]; k=pd.Series(fam(a.kin),index=a.index); key=K(a); c0,c9=key.map(p[0.0]),key.map(p[9.81]); y=1000*(a.climb-b.climb); print(af,T,'bodies with a tested plan',c9.notna().sum(),'of',len(a))
        for n,q in (('single body with weight goes towards',c9>1),('... goes away',c9<-1),('without weight towards, with weight away',(c0>1)&(c9<-1)),('towards in both',(c0>1)&(c9>1)),('off the bed, with weight towards',(c9>1)&(a.place==2)),('off the bed, with weight away',(c9<-1)&(a.place==2))):
            if q.sum()>9: line(f'{n} n {q.sum()} fam {k[q].nunique()}',y[q],a.cell[q],k[q])
