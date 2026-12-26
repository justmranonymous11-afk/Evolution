# Do the bodies turn as told, without and with weight? Reads 'wave_refute turn' (several files).
import sys; sys.path.insert(0,'/tmp/claude-0/s/649938565476/scratchpad/wt/wave/scratch/evo_tools')
from an_refute import *
for f in sys.argv[1:]:
    d=pd.read_csv(f,sep='\t'); d['own']=d.own_right-d.own_left; d['yaw']=d.yaw_right-d.yaw_left; d['c1']=1000*(d.to1-d.away1); d['c2']=1000*(d.to2-d.away2)
    a=d[d.g==0].set_index('id'); b=d[d.g>0].set_index('id'); k=pd.Series(fam(a.kin),index=a.index); print(f,len(a),'plans, families',k.nunique(),'bodies',a.copies.sum())
    for n,x in (('no weight',a),('with weight',b)):
        print(f' {n}: sink in 8 s median {x.dz.median()*100:.0f} cm; path {1000*x.path.median():.0f} mm; ahead/path {(x.ahead/x.path).median():.2f}; up.z median {x.upl.median():.2f}, plans rolled over (up.z<0) {(x.upl<0).mean():.2f}')
        print(f'    turn as told, own frame: right way {(x.own>.1).sum()} none {(x.own.abs()<=.1).sum()} wrong {(x.own<-.1).sum()} | seen from above: right way {(x.yaw<-.1).sum()} none {(x.yaw.abs()<=.1).sum()} wrong {(x.yaw>.1).sum()}')
        for c,t in (('c1','own frame (the sea)'),('c2','level frame (the test)')):
            print(f'    to the light, + minus -, {t}: towards {(x[c]>1).sum()} neither {(x[c].abs()<=1).sum()} away {(x[c]<-1).sum()} | median {x[c].median():.1f} mm, mean {x[c].mean():.1f}')
            line('       mean mm',x[c],x.cell,k)
    print(' both: ',pd.crosstab(np.sign((a.c1).where(a.c1.abs()>1,0)),np.sign((b.c1).where(b.c1.abs()>1,0))).to_string())
    q=a.swam==1; print(' swimmers of the world: c1 no weight',np.round(a.c1[q].values,0),' with',np.round(b.c1[q].values,0),' copies',a.copies[q].values,'dens',a.dens[q].values, 'cell', a.cell[q].values)
    for lo,hi in ((0,1027),(1027,1040),(1040,1058),(1058,2000)):
        q=(a.dens>=lo)&(a.dens<hi)
        if q.sum()>4: print(f'  density {lo}-{hi}: n {q.sum()} towards without weight {(a.c1[q]>1).mean():.2f} away {(a.c1[q]<-1).mean():.2f} | with weight towards {(b.c1[q]>1).mean():.2f} away {(b.c1[q]<-1).mean():.2f}')
