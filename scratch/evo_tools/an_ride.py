import sys,pandas as pd,numpy as np
# usage: an_ride.py base.tsv arm.tsv ... ; paired by body with the untouched world, treated bodies only
base=pd.read_csv(sys.argv[1],sep='\t').set_index('id')
def grp(d):
    g=np.where(d.bed0==1,'bed','water'); p=np.where(d.gut>0.02,'gut',np.where(d.photo>0.05,'photo','other')); return pd.Series(g,index=d.index)+'/'+p
for f in sys.argv[2:]:
    a=pd.read_csv(f,sep='\t').set_index('id'); a['g']=grp(a)
    j=a.join(base[['ticks','alive','fixed','ing','ox','births','denied','path','cells']],rsuffix='_b')
    t=j[j.treated==1]; c=j[j.treated==0]
    print('#####',f,'treated',len(t),'path m med',t.path.median().round(4),'body len',(t.path/t.len).median().round(2),'cells left',(t.cells>1).mean().round(3),'base',(t.cells_b>1).mean().round(3))
    for g,x in list(t.groupby('g'))+[('all',t)]:
        if len(x)<30: continue
        out=[]
        for v in ('fixed','ing'):
            d=(x[v]-x[v+'_b']); m=x[v+'_b'].mean(); out.append('%s %.2f->%.2f (%+.1f%% se %.1f)'%(v,m,x[v].mean(),100*d.mean()/max(x.fixed_b.mean()+x.ing_b.mean(),1e-9),100*d.std()/np.sqrt(len(d))/max(x.fixed_b.mean()+x.ing_b.mean(),1e-9)))
        net=(x.fixed+x.ing-x.ox)-(x.fixed_b+x.ing_b-x.ox_b)
        db=x.births-x.births_b; dn=(x.births+x.denied/50.)-(x.births_b+x.denied_b/50.)
        print('  %-12s n %5d '%(g,len(x)),' | '.join(out),'| net %+.2f se %.2f'%(net.mean(),net.std()/np.sqrt(len(x))),'| births %.3f->%.3f se %.3f'%(x.births_b.mean(),x.births.mean(),db.std()/np.sqrt(len(x))),'| mature steps %.1f->%.1f'%(x.denied_b.mean(),x.denied.mean()),'| alive %.3f->%.3f'%(x.alive_b.mean(),x.alive.mean()))
