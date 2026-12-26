import sys,numpy as np,pandas as pd
# wave_pay cross tables: every start body lived once with its strokes (paid), once without (none) and, if run, once without but charged (price).
# an_pay.py [group=strokers|family|carriers|placebo|nerve] [t=2048] [short] PREFIX...   several prefixes are pooled, each is a stratum of its own
rng=np.random.default_rng(1); FAM=0.85
def families(s):
    # families by shared genes: single linkage on the share of equal weights in shared loci
    G=[{int(l.split(':')[0]):np.array(l.split(':')[1].split(','),int) for l in g.split(';')} for g in s.innov]; n=len(G); lab=list(range(n))
    def root(i):
        while lab[i]!=i: lab[i]=lab[lab[i]]; i=lab[i]
        return i
    for i in range(n):
        for j in range(i):
            if root(i)==root(j): continue
            a,b=G[i],G[j]; k=set(a)&set(b); tot=len(set(a)|set(b))
            if k and np.mean([np.mean(a[x]==b[x]) for x in k])*len(k)/tot>=FAM: lab[root(i)]=root(j)
    return np.array([root(i) for i in range(n)])
def load(p,group,t):
    s=pd.read_csv(p+'.start',sep='\t').set_index('id'); d=pd.read_csv(p+'.tsv',sep='\t'); d=d[d.t==t].copy()
    d['inc']=d.fixed+d.ing; d['net']=d.inc-d.ox; d['F']=d.alive+d.desc
    d['speed']=1000*d.path/(d.ticks/32).clip(lower=1); d['lasting']=1000*d.way/(d.ticks/32).clip(lower=1)
    X={k:d[d.kind==k].set_index('id') for k in d.kind.unique()}
    free=(s.anch==0)&(s.land==0)
    if group=='strokers': i=s.index[(s.stroker==1)&free]
    elif group=='family': c=s[(s.stroker==1)&free]; f=families(c); u,n=np.unique(f,return_counts=True); i=c.index[f==u[n.argmax()]]
    elif group=='rest': c=s[(s.stroker==1)&free]; f=families(c); u,n=np.unique(f,return_counts=True); i=c.index[f!=u[n.argmax()]]
    elif group=='carriers': i=s.index[(s.carrier==1)&(X['paid'].paid.reindex(s.index).fillna(0)>0)]
    elif group=='placebo': i=s.index[(s.carrier==0)&(s.nodes>1)&free]
    elif group=='nerve': i=s.index[(s.carrier==0)&(s.nodes>1)&free&(s.neural>0.01)]
    i=[x for x in i if all(x in X[k].index for k in X)]; s=s.loc[i].copy()
    s['fam']=families(s) if group in ('strokers','carriers','rest') and len(s) else (0 if group=='family' else s.cell)
    return s,{k:X[k].loc[i] for k in X}
def boot(x,cl,n=800):
    # whole clusters are drawn again inside each stratum
    r=[]; P=[]
    for v,c in zip(x,cl):
        if len(v)==0: continue
        u,j=np.unique(c,return_inverse=True); P.append((np.bincount(j,weights=v),np.bincount(j)))
    for _ in range(n):
        a=b=0
        for v,m in P: k=rng.integers(0,len(v),len(v)); a+=v[k].sum(); b+=m[k].sum()
        r.append(a/b)
    return np.std(r),np.percentile(r,[2.5,97.5])
def main():
    group='strokers'; t=2048; ps=[]; short=False
    for v in sys.argv[1:]:
        if v.startswith('group='): group=v[6:]
        elif v.startswith('t='): t=int(v[2:])
        elif v=='short': short=True
        else: ps.append(v)
    L=[load(p,group,t) for p in ps]; S=[l[0] for l in L]; D=[l[1] for l in L]; n=sum(map(len,S))
    print('##',' '.join(p.split('/')[-1] for p in ps),'| group',group,'| ticks',t,'| bodies',n,'cells',sum(s.cell.nunique() for s in S),'families',sum(s.fam.nunique() for s in S),'largest',[int(s.fam.value_counts().iloc[0]) if len(s) else 0 for s in S])
    if n<3: return
    K=[k for k in ('paid','none','price') if all(k in d for d in D)]
    A=[('paid','none')]+([('paid','price'),('price','none')] if 'price' in K else [])
    m=lambda k,c:np.concatenate([x[k][c].values.astype(float) for x in D]).mean()
    print('   while stroking %.2f mm/s, over 4 s %.2f mm/s, paid %.1f uJ per tick'%(m('paid','speed'),m('paid','lasting'),sum(x['paid'].paid.sum() for x in D)/max(1,sum(x['paid'].ticks.sum() for x in D)))+(', charged without strokes %.1f'%(sum(x['price'].taken.sum() for x in D)/max(1,sum(x['price'].ticks.sum() for x in D))) if 'price' in K else ''))
    print('   %-9s'%''+''.join('%9s'%k for k in K)+''.join(' | %-40s'%('%s - %s (se cell, se family) [95 %%]'%a) for a in A))
    C=['inc','ing','ox','net','births','alive','F','dbio','ticks'] if short else ['inc','fixed','ing','ox','net','births','alive','dborn','desc','F','dbio','dstrokers','ticks','denied','par','depth','z','np','temp','crowd','mass','cells','own','bedf','surff','anchf','rel','lasting']
    for c in C:
        o=''
        for p,q in A:
            x=[(d[p][c].astype(float)-d[q][c].astype(float)).values for d in D]; mean=np.concatenate(x).mean()
            sc,rc=boot(x,[s.cell.values for s in S]); sf,rf=boot(x,[s.fam.values for s in S]); rg=rc if sc>=sf else rf; base=m('none',c)
            o+=' | %+8.3f %+6.1f%% (%.3f %.3f) [%.2f %.2f]'%(mean,100*mean/base if base else 0,sc,sf,rg[0],rg[1])
        print('   %-9s'%c+''.join('%9.3f'%m(k,c) for k in K)+o)
main()
