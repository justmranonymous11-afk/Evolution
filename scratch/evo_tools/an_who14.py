# One line per stored state: who the bodies that stroke were.
import sys,numpy as np,pandas as pd,collections
from an_who import *
from an_who2 import K,M,load
from an_who3 import rows
def main(d,T):
    B,F,s=load(d); fam,_,_=lineage(B,K); E=env(d); at={int(c):i for i,c in enumerate(B['child'])}
    P=pd.read_csv(d.rstrip('/').rsplit('/',1)[0]+'/cells.tsv',sep='\t',header=None,names='c lat lon nb'.split()).set_index('c')
    print('tick | strokers | families, largest (share) | cells | latitude 10 50 90 % | parts muscle nerve gut photo density | carbon age old reserve | place: surface bed mid-water anchored land % | above, below m | stroke size, command (sd in time), swum mm/s, paid uJ/tick | temperature C, light, nutrient, bodies in cell')
    for t in T:
        x=rows(s,t); x=x[(x['flag']&1)>0]; n=len(x)
        if not n: print(t,'none'); continue
        f=collections.Counter(fam.get(int(i),-int(i)) for i in x['id']); k,v=f.most_common(1)[0]; e=E[E['tick']==t]; e=e[np.argsort(e['cell'])]; m=lambda a:np.median(a); g=[B[at[int(i)]]['c'] for i in x['id'] if int(i) in at]; la=P.lat[x['cell']].values; p=100*np.bincount(x['place'],minlength=5)/n; r=np.maximum(x['n'],1)
        print(f"{t} | {n} | {len(f)}, {k} ({v/n:.2f}) | {len(np.unique(x['cell']))} | {' '.join('%.0f'%q for q in np.percentile(la,[10,50,90]))} | {m(x['nodes']):.0f} {m(x['muscle']):.3f} {m(x['neural']):.3f} {m([q['gut'] for q in g]):.2f} {m([q['photo'] for q in g]):.2f} {m(x['rho']):.0f} | {m(x['bio']):.0f} {m(x['age']):.0f} {m(x['sen']):.2f} {m(x['res']):.2f} | {' '.join('%.0f'%q for q in p)} | {m(x['depth']):.1f}, {m(x['z']):.1f} | {m(x['ampm']):.2f}, {m(x['a0m']):+.2f} ({m(x['a0sd']):.3f}), {m(x['path']/r)*32000:.1f}, {m(x['paid']/r):.0f} | {m(e['temp'][x['cell']])-273.15:.1f}, {m(e['par'][x['cell']]):.2f}, {m(e['np'][x['cell']]):.2f}, {m(e['n'][x['cell']]):.0f}")
main(sys.argv[1],[int(q) for q in sys.argv[2:]])
