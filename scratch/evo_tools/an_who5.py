# The queue for births at the limit of 8,192 bodies: which cells were served when, and what that did to a group.
import sys,numpy as np,pandas as pd,collections
from an_who import *
from an_who2 import K,M,load
def queue(d,T,sel='K'):
    B,F,s=load(d); full=s[(s['flag']&8)>0]; got=exp=0.
    print('window | births on the planet: middle half of the cell numbers, share from the busiest 200 cells | turns: births per ripe body and ecology step, planet; cells of the group (weighted with its bodies) | group: ripe body-steps, births, births per ripe step')
    for t1,t2 in zip(T[:-1],T[1:]):
        m=(B['tick']>t1)&(B['tick']<=t2); two=B['pb']>0; c=B['cell'][m]; h=np.sort(np.bincount(c,minlength=2562))[::-1]
        # parents, by their cell at the last full row
        pos={}; den=np.zeros(2562); bir=np.zeros(2562); w=np.zeros(2562); kd=kb=0.
        for t in range(t1,t2,512):
            x=full[full['tick']==t]; y=full[full['tick']==t+512]; k=K(y['cls']) if sel=='K' else (y['cls']&15)==int(sel); den+=np.bincount(y['cell'],y['denied'],minlength=2562); kd+=y['denied'][k].sum(); w+=np.bincount(x['cell'][K(x['cls']) if sel=='K' else (x['cls']&15)==int(sel)],minlength=2562)
        bir=np.bincount(c,minlength=2562).astype(float); g=lambda q:K(q) if sel=='K' else (q&15)==int(sel)
        kb=(np.where(two,.5,1.)*g(B['a']['cls']))[m].sum()+(np.where(two,.5,0.)*g(B['b']['cls']))[m].sum()
        turn=bir.sum()/(bir.sum()+den.sum()); u=w>0; tk=(w[u]*bir[u]).sum()/max((w[u]*(bir[u]+den[u])).sum(),1)
        print(f"{t1}-{t2} | {np.percentile(c,25):.0f}..{np.percentile(c,75):.0f}, {h[:200].sum()/max(m.sum(),1):.2f} | {turn:.4f}; {tk:.4f} ({tk/turn:.2f} times) | {kd+kb:.0f}, {kb:.1f}, {kb/max(kd+kb,1):.4f} | bodies {w.sum()/((t2-t1)//512):.0f}"); got+=kb; exp+=(kd+kb)*turn
    print(f'all windows: births {got:.0f}, at the chance of the whole planet per ripe step {exp:.0f}')
if __name__=='__main__': queue(sys.argv[1],[int(x) for x in sys.argv[3:]],sys.argv[2])
