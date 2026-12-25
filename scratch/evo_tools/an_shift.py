import sys,pandas as pd,numpy as np
# one-time displacement: paired by body with the untouched world, last snapshot; bed/water x eats/light-only
b=pd.read_csv(sys.argv[1],sep='\t'); b=b[b.dt==b.dt.max()].set_index('id')
def L(n,x):
    inc=x.fixed+x.ing; ib=x.fixed_b+x.ing_b; D=(inc-ib); N=D-(x.ox-x.ox_b); se=lambda v:v.std()/np.sqrt(len(v)); B=x.births-x.births_b
    print('  %-10s n %5d income %.2f->%.2f (%+.1f%% se %.1f, sd of change %.0f%%) ing %.2f->%.2f net %+.2f se %.2f | births %.3f->%.3f se %.3f | alive %.3f->%.3f'%(n,len(x),ib.mean(),inc.mean(),100*D.mean()/ib.mean(),100*se(D)/ib.mean(),100*D.std()/ib.mean(),x.ing_b.mean(),x.ing.mean(),N.mean(),se(N),x.births_b.mean(),x.births.mean(),se(B),x.alive_b.mean(),x.alive.mean()))
for f in sys.argv[2:]:
    a=pd.read_csv(f,sep='\t'); a=a[a.dt==a.dt.max()].set_index('id'); j=a.join(b,rsuffix='_b'); t=j[(j.treated==1)&(j.moved>0)]
    print('#####',f,'moved m median %.3f'%t.moved.median(),'changed cell %.2f'%(t.cell!=t.cell_t0).mean())
    for bb in (1,0):
        for gg in ('gut','light'):
            x=t[(t.bed_b==bb)&((t.gut>.02) if gg=='gut' else (t.gut<=.02))]
            if len(x)>10: L(('bed/' if bb else 'water/')+gg,x)
    L('all',t)
