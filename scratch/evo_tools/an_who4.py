# Strokers against bodies of the same cell, same number of parts and same place in the water that do not stroke: income, young, end of life in the next 512 ticks.
import sys,numpy as np,pandas as pd,collections
from an_who import *
from an_who2 import K,M,load
rng=np.random.default_rng(5)
def table(d,t1,t2,step=512):
    B,F,s=load(d); full=s[(s['flag']&8)>0]; Y=collections.Counter(); W=collections.defaultdict(float)
    out=[]
    for t in range(t1,t2,step):
        x=full[full['tick']==t]; y=full[full['tick']==t+step]; m=(B['tick']>t)&(B['tick']<=t+step); y1=collections.defaultdict(float)
        for p,q in ((B['pa'][m],np.where(B['pb'][m]>0,.5,1.)),(B['pb'][m],np.where(B['pb'][m]>0,.5,0.))):
            for i,w in zip(p,q): y1[int(i)]+=w
        yi={int(i):k for k,i in enumerate(y['id'])}; f=F[(F.tick>t)&(F.tick<=t+step)]; fd=dict(zip(f.id,f.fate))
        j=np.array([yi.get(int(i),-1) for i in x['id']]); al=j>=0
        D=pd.DataFrame(dict(t=t,id=x['id'],cell=x['cell'],nodes=x['nodes'],place=x['place'],age=x['age'],bio=x['bio'],sen=x['sen'],res=x['res'],muscle=x['muscle'],neural=x['neural'],rho=x['rho'],S=(x['flag']&1)>0,k=x['cls']&15,
          young=[y1.get(int(i),0.) for i in x['id']],alive=al,hunger=[fd.get(int(i),0) in (2,10) for i in x['id']],old=[fd.get(int(i),0)==17 for i in x['id']],other=[fd.get(int(i),0) in (1,11,12,13,14,15,16,18,19,20) for i in x['id']]))
        for n in ('fixed','ing','ox','sen'): D['d'+n]=np.where(al,y[n][np.maximum(j,0)]-x[n],np.nan)
        D['den']=np.where(al,y['denied'][np.maximum(j,0)],np.nan); D['paid']=np.where(al,y['paid'][np.maximum(j,0)],np.nan); D['ready']=(x['bio']-0>=0)
        out.append(D)
    return pd.concat(out,ignore_index=True)
def pair(d,t1,t2,who='S',age=0,ctl='M',D=None):
    D=table(d,t1,t2) if D is None else D; D=D[(D.nodes>=3)&(D.place<3)]; D['ab']=np.digitize(D.age,[256,1024,2048,4096]) if age else 0
    s=D[D.S] if who=='S' else D[D.k==15]; c={'M':D[(~D.S)&(D.k!=15)&(D.muscle>.02)],'13':D[(~D.S)&(D.k==13)],'P':D[(~D.S)&(D.k!=15)]}[ctl]
    key=['t','cell','nodes','place','ab']; v=['young','alive','hunger','old','other','dfixed','ding','dox','dsen','den','bio','res','age','sen','muscle','neural','rho']
    g=c.groupby(key)[v].mean(); m=s.join(g,on=key,rsuffix='_c'); ok=m['young_c'].notna(); m=m[ok]
    print(f"\n{t1}-{t2} {who} against {ctl}: {len(m)} of {len(s)} body-windows of 512 ticks with a like body (same cell, parts, place{', age class' if age else ''}); {m.cell.nunique()} cells, {m.id.nunique()} bodies")
    if len(m)<8: return m
    u=m.cell.unique(); G={c:q for c,q in m.groupby('cell')}
    for k in v:
        z=(m[k].astype(float)-m[k+'_c'].astype(float)); 
        q=[(np.nansum(x_:=(G[i][k].astype(float)-G[i][k+'_c'].astype(float)).values),np.isfinite(x_).sum()) for i in u]; q=np.array(q)
        bs=[(lambda r:q[r,0].sum()/max(q[r,1].sum(),1))(rng.integers(0,len(u),len(u))) for _ in range(1000)]; lo,hi=np.percentile(bs,[2.5,97.5])
        print(f"  {k:8s} strokers {np.nanmean(m[k].astype(float)):10.3f}  like {np.nanmean(m[k+'_c'].astype(float)):10.3f}  difference {np.nanmean(z):+9.3f} ({lo:+.3f}..{hi:+.3f}) {'*' if lo*hi>0 else ''}")
    return m
if __name__=='__main__':
    d,w,c=sys.argv[1:4]; T=[int(x) for x in sys.argv[4:]]
    for a,b in zip(T[:-1],T[1:]):
        D=table(d,a,b)
        for q in c.split(','): pair(d,a,b,w[0],'a' in w,q,D)
