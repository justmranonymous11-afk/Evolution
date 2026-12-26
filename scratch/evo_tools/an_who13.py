# Rise against fall: young, hunger, inheritance per body and 1,000 ticks in two windows, and how many of the births came from the place of the group in the queue.
import sys,numpy as np
from an_who import *
from an_who2 import K,M,load
from an_who3 import rows
rng=np.random.default_rng(9)
def part(B,F,s,t1,t2):
    full=[t for t in np.unique(s['tick'][(s['flag']&8)>0]) if t1<=t<t2]; n=np.zeros(2562)
    for t in full: x=rows(s,t); n+=np.bincount(x['cell'][K(x['cls'])],minlength=2562)*512.
    m=(B['tick']>t1)&(B['tick']<=t2); two=B['pb']>0; ka=K(B['a']['cls'])&(B['pa']>0); kb=K(B['b']['cls'])&two; sh=np.where(two,.5,1.)*ka+.5*kb; ch=K(B['c']['cls'])
    g=lambda v,q:np.bincount(B['cell'][m&q],v[m&q],minlength=2562)
    y=g(sh,sh>0); born=g(ch.astype(float),ch); keep=g(sh,(sh>0)); inh=born-keep     # inheritance: children with all parts minus share of the parents
    f=F[(F.tick>t1)&(F.tick<=t2)&K(F.cls.values.astype(int))]; c=f.cell.values.astype(int); fa=f.fate.values
    los=np.bincount(c[fa!=3][fa[fa!=3]!=4],minlength=2562).astype(float); back=np.bincount(c[fa==3],minlength=2562).astype(float)
    return n,y,inh,los,back
def main(d,a,b):
    B,F,s=load(d); P=[part(B,F,s,*map(int,w.split('-'))) for w in (a,b)]
    def r(W,p): n=(p[0]@W)/1000; return np.array([p[1]@W/n,p[2]@W/n,-(p[3]@W)/n,p[4]@W/n])
    one=np.ones(2562); used=np.flatnonzero((P[0][0]+P[1][0])>0); R=[]
    for _ in range(2000):
        W=np.bincount(rng.choice(used,len(used)),minlength=2562).astype(float); R.append(r(W,P[1])-r(W,P[0]))
    R=np.array(R); u,v=r(one,P[0]),r(one,P[1]); print(f"per body and 1,000 ticks | {a} | {b} | change (95 % by cells) | share of the change"); D=v-u
    for i,n in enumerate(('young of parents with all parts','inheritance: gained minus lost','deaths and into spores','out of spores')): print(f"  {n:34s} {u[i]:+.3f} {v[i]:+.3f} {D[i]:+.3f} ({np.percentile(R[:,i],2.5):+.3f}..{np.percentile(R[:,i],97.5):+.3f}) {100*D[i]/D.sum():.0f} %")
    print(f"  {'net':34s} {u.sum():+.3f} {v.sum():+.3f} {D.sum():+.3f} ({np.percentile(R.sum(1),2.5):+.3f}..{np.percentile(R.sum(1),97.5):+.3f})")
main(*sys.argv[1:4])
