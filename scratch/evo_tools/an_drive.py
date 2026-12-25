import sys,pandas as pd,numpy as np
# forced swimmers: usage an_drive.py base.tsv arm.tsv... ; same body with and without forced full drive
base=pd.read_csv(sys.argv[1],sep='\t').set_index('id')
def se(x): return x.std()/np.sqrt(len(x))
for f in sys.argv[2:]:
    a=pd.read_csv(f,sep='\t').set_index('id')
    j=a.join(base[[c for c in base.columns if c not in('treated','cell','len','muscle','gut','photo','nodes','z0','bed0','bio0')]],rsuffix='_b')
    for nm,x in (('forced',j[j.treated==1]),('untouched muscular',j[(j.treated==0)&(j.muscle>0.02)&(j.nodes>1)])):
        if len(x)<20: continue
        print('#####',f,nm,'n',len(x),'stroke ticks %.2f'%(x.strokes/x.ticks).mean())
        for g,y in [('all',x),('bed',x[x.bed0==1]),('water',x[x.bed0==0])]:
            if len(y)<20: continue
            inc=(y.fixed+y.ing); ib=(y.fixed_b+y.ing_b); s=y.ticks/8
            v=(y.act/(y.ticks/32))
            print('  %-6s n %4d speed m/s q50,90 %.4f %.4f path m %.3f (%.1f len) | paid uJ/tick %.0f = %.3f umolC/step | uJ/m %.2e = %.1f umolC/m'%(g,len(y),v.median(),v.quantile(.9),y.act.mean(),(y.act/y.len).median(),(y.paid.sum()/y.ticks.sum()),(y.paid.sum()/y.ticks.sum())*8/150000,y.paid.sum()/max(y.act.sum(),1e-12),y.paid.sum()/max(y.act.sum(),1e-12)/150000))
            print('         income %.2f->%.2f (%+.1f%% se %.1f; ing %.2f->%.2f) burnt %.2f->%.2f | net %+.2f se %.2f of %.2f | births %.3f->%.3f (se %.3f) mature steps %.1f->%.1f | alive %.3f->%.3f (se %.3f) | on bed %.2f->%.2f height %.2f->%.2f cells>1 %.3f->%.3f sen %.0f->%.0f'%(ib.mean(),inc.mean(),100*(inc-ib).mean()/ib.mean(),100*se(inc-ib)/ib.mean(),y.ing_b.mean(),y.ing.mean(),y.ox_b.mean(),y.ox.mean(),
              ((inc-y.ox)-(ib-y.ox_b)).mean(),se((inc-y.ox)-(ib-y.ox_b)),(ib-y.ox_b).mean(),y.births_b.mean(),y.births.mean(),se(y.births-y.births_b),y.denied_b.mean(),y.denied.mean(),y.alive_b.mean(),y.alive.mean(),se(y.alive-y.alive_b),y.bedf_b.mean() if 'bedf_b' in y else np.nan,y.bedf.mean(),y.zm_b.mean() if 'zm_b' in y else np.nan,y.zm.mean(),(y.cells_b>1).mean(),(y.cells>1).mean(),y.sen_b.mean()/1e3,y.sen.mean()/1e3))
