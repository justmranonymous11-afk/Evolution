# Reader of wave_refute. fall FILE | aim FILE | strokes FILE [leave-out-list of innovation numbers]
import sys,numpy as np,pandas as pd
rng=np.random.default_rng(11)
def fam(kins):
    "families by shared genes: two bodies are kin if at least 80 % of the innovation numbers of the smaller list are in the larger"
    u={}; sets=[]; lab=[]
    for k in kins:
        if k in u: lab.append(u[k]); continue
        s=frozenset(str(k).split(',')); hit=-1
        for i,(q,_) in enumerate(sets):
            if len(s&q)>=.8*max(len(s),len(q)): hit=i; break
        if hit<0: sets.append((s,0)); hit=len(sets)-1
        u[k]=hit; lab.append(hit)
    return np.array(lab)
def boot(v,g,n=2000):
    "mean of v and its standard error when whole groups are drawn again"
    v=np.asarray(v,float); _,k=np.unique(g,return_inverse=True); s=np.bincount(k,v); c=np.bincount(k); m=len(s)
    r=[(lambda q:s[q].sum()/c[q].sum())(rng.integers(0,m,m)) for _ in range(n)]
    return v.mean(),np.std(r)
def line(name,v,cells,fams,base=None):
    a,s1=boot(v,cells); _,s2=boot(v,fams); s=max(s1,s2)
    print(f"  {name:32s} {a:+10.4g}  se {s1:.3g} cells / {s2:.3g} families  = {a/max(s,1e-12):+.1f} se"+(f"   of {base:.4g} ({100*a/base:+.1f} %, se {100*s/abs(base):.1f})" if base else ''))
def pair(d,t,cols):
    d=d[d.t==t]; a=d[d.treated==1].set_index('id'); b=d[d.treated==0].set_index('id'); i=a.index.intersection(b.index); return a.loc[i],b.loc[i]
def fall(f):
    d=pd.read_csv(f,sep='\t'); d=d[d.n>=24]; d['v']=d.dz/d.n*32*1000
    p=d.pivot(index='id',columns='muscle_set',values='v').dropna(); x=d[d.muscle_set=='own'].set_index('id').loc[p.index]
    p.columns=[str(c) for c in p.columns]; lo,hi=p['0.019'],p['0.021']
    k=(x.dens>1027); print(f"{f}: {len(p)} bodies, heavier than water {k.sum()}, parts median {x.nodes.median()}")
    print('  median speed mm/s: one-ball law',round(lo[k].median(),1),' jointed law',round(hi[k].median(),1),' ratio of the medians %.2f'%(lo[k].median()/hi[k].median()),' share of bodies faster with 0.019: %.2f'%((lo[k]<hi[k]).mean()),' ceiling 120 reached with 0.019 by %.2f'%((lo[k]<-119).mean()))
    # by hand: v = sqrt(2 (drho) V g / (rho Cd A)), A seen from above at the end of the fall
    dr=x.dens-1025; A=np.where(x.topend>0,x.topend,x.top)
    h=lambda cd,A:1000*np.sqrt(np.maximum(2*dr*x.vol*9.81/(1025*cd*A),0))
    ball=np.pi*x.req**2
    print('  area from above / area of the one ball, median %.2f [%.2f..%.2f]'%tuple(np.percentile(A/ball,[50,10,90])))
    for cd in (.44,.6,.8,1.0,1.2,2.0): v=h(cd,A); print(f"  by hand, true area, drag number {cd}: median {np.median(v[k]):.1f} mm/s; one-ball law is {np.median((-lo[k]/v[k])):.2f} times, jointed law {np.median((-hi[k]/v[k])):.2f} times that")
    v=h(.44,ball); print(f"  check of the one-ball law by hand (0.44, one ball): median {np.median(np.minimum(v[k],120)):.1f}")
    for a,b in ((3,3),(4,5),(6,8),(9,99)):
        q=k&(x.nodes>=a)&(x.nodes<=b)
        if q.sum()>5: print(f"  parts {a}-{b}: n {q.sum()} one-ball {lo[q].median():.1f} jointed {hi[q].median():.1f} by hand (1.0, true area) {-np.median(h(1.0,A)[q]):.1f}")
def aim(f):
    d=pd.read_csv(f,sep='\t')
    for t in sorted(d.t.unique()):
        a,b=pair(d,t,None); al=(a.n==t)&(b.n==t); a,b=a[al],b[al]; c=a.cell; k=fam(a.kin); print(f"{f} t {t}: {len(a)} bodies alive in both, cells {c.nunique()}, families {len(set(k))}; contrast over 1 m median {a.contrast.median():.3f}, 90 % {a.contrast.quantile(.9):.3f}; |turn| {a.turn.median():.3f}; path mm {1000*a.path.median():.0f}; water mm {1000*a.water.median():.0f}")
        line('climb to light, + minus -, mm',1000*(a.climb-b.climb),c,k); line('   + alone, mm',1000*a.climb,c,k); line('   - alone, mm',1000*b.climb,c,k)
        for lo,hi in ((0,.02),(.02,.1),(.1,.3),(.3,9)):
            q=(a.contrast>=lo)&(a.contrast<hi)
            if q.sum()>9: x=1000*(a.climb-b.climb)[q]; line(f'   contrast {lo}-{hi} per m, n {q.sum()}',x,c[q],k[q.values])
        line('light at the body, + minus -',a.light-b.light,c,k,b.light.mean())
        line('income, + minus -',(a.fixed+a.ing)-(b.fixed+b.ing),c,k,(b.fixed+b.ing).mean())
        for p,n in ((0,'surface'),(1,'bed'),(2,'mid-water')):
            q=(a.place==p); 
            if q.sum()>9: line(f'   climb, {n}, n {q.sum()}',1000*(a.climb-b.climb)[q],c[q],k[q.values])
def strokes(f,out=None):
    d=pd.read_csv(f,sep='\t')
    for t in sorted(d.t.unique()):
        a,b=pair(d,t,None); k=pd.Series(fam(a.kin),index=a.index); print(f"\n{f} t {t}: {len(a)} bodies, cells {a.cell.nunique()}, families {k.nunique()} (largest {k.value_counts().iloc[0]})")
        if out is not None: own=set(k[a.index.isin(out)]); print('  families of the named swimmers',{int(q):int((k==q).sum()) for q in own})
        for p,n in ((2,'mid-water'),(1,'bed'),(0,'surface')):
            for tag,q in (('all',a.place==p),)+((('without the named families',(a.place==p)&~k.isin(own)),('only the named families',(a.place==p)&k.isin(own))) if out is not None else ())+(('muscle over 0.08',(a.place==p)&(a.muscle>.08)),):
                if q.sum()<10: continue
                x,y,c,g=a[q],b[q],a.cell[q],k[q]; print(f" {n}, {tag}: n {q.sum()} cells {c.nunique()} families {g.nunique()} | paid {(x.paid/x.n).median():.0f} uJ per tick, density {x.dens.median():.0f}")
                inc=lambda z:z.fixed+z.ing
                line('income',inc(x)-inc(y),c,g,inc(y).mean()); line('income less burnt',inc(x)-x.burnt-inc(y)+y.burnt,c,g,(inc(y)-y.burnt).mean()); line('income per tick alive x 1000',1000*(inc(x)/x.n-inc(y)/y.n),c,g,(1000*inc(y)/y.n).mean())
                line('young',x.births-y.births,c,g,y.births.mean()); line('alive',x.alive-y.alive,c,g,y.alive.mean()); line('light',x.light-y.light,c,g,y.light.mean()); line('higher by, mm',1000*(y.zmean-x.zmean),c,g); line('share of time on the bed',x.bed-y.bed,c,g,y.bed.mean())
                m=(x.nmid>8)&(y.nmid>8); line('rise in mid-water, mm/s',1000*(x.vmid-y.vmid)[m],c[m],g[m],1000*y.vmid[m].mean())
if __name__=='__main__':
    m=sys.argv[1]
    if m=='fall': fall(sys.argv[2])
    if m=='aim': aim(sys.argv[2])
    if m=='strokes': strokes(sys.argv[2],[int(x) for x in sys.argv[3].split(',')] if len(sys.argv)>3 else None)
