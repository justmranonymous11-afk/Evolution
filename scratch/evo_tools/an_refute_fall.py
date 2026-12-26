# Was the fall of a stroker family more than what families do? Second route: every family of the planet is judged by the same rule.
# Descendants are counted by gene share: every body alive at the end is handed back through its births, one half to each parent, to the bodies alive at the start.
# Usage: an_refute_fall.py DIR FOUNDER BACK LEN t1 t1 ...   other families = all bodies of one mother line that was one body BACK ticks earlier, at least 40 grown members.
# The founder's family = its young of either parent as long as they keep all four parts of a stroker.
import sys,glob,numpy as np
F='<f4'; G=[('t9',F,9),('w0',F,8),('w1',F,8),('nodes','u1'),('cls','u1'),('loci','u1'),('pad','u1')]
BR=np.dtype([('tick','<u4'),('child','<u4'),('pa','<u4'),('pb','<u4'),('gen','<u4'),('cell','<u2'),('kind','u1'),('ok','u1'),('ma',F),('mb',F),('c',G),('a',G),('b',G),('x',G)])
SN=np.dtype([('tick','<u4'),('id','<u4'),('age','<u4'),('cell','<u2'),('nodes','u1'),('place','u1'),('cls','u1'),('flag','u1'),('n','<u2')]+[(k,F) for k in 'x y z depth bio atp sen damage rho r muscle neural fixed ing ox amp a0 a1 res ampm a0m a0sd a1m path paid'.split()]+[(k,'<u2') for k in ('on','strokes','denied','neg')])
d,founder,back,L=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]); T=[int(x) for x in sys.argv[5:]]
B=np.concatenate([np.fromfile(f,BR)[['tick','child','pa','pb','c']] for f in sorted(glob.glob(d+'/births_*.bin'))])
S=np.concatenate([(lambda s:s[(s['flag']&8)>0])(np.fromfile(f,SN)) for f in sorted(glob.glob(d+'/snap_*.bin'))])
M=np.zeros(int(max(B['child'].max(),S['id'].max()))+1,np.int64); M[B['child']]=B['pa']; BT=np.zeros(len(M),np.int64); BT[B['child']]=B['tick']
def up(ids,t):
    "mother line ancestor that was born at or before tick t"
    a=ids.astype(np.int64).copy()
    while True:
        q=(BT[a]>t)&(M[a]>0)
        if not q.any(): return a
        a[q]=M[a[q]]
# the founder's family, birth by birth
ISF=np.zeros(len(M),bool); ISF[founder]=True
o_=np.argsort(B['tick'],kind='stable'); B=B[o_]
for c,p,q,k in zip(B['child'].tolist(),B['pa'].tolist(),B['pb'].tolist(),(B['c']['cls']&15).tolist()):
    if k==15 and (ISF[p] or (q and ISF[q])): ISF[c]=True
def back_to(y,t):
    w=np.zeros(len(M)); w[y['id']]=1.; i=np.searchsorted(B['tick'],t,side='right'); j=np.searchsorted(B['tick'],int(y['tick'][0]),side='right')
    for c,p,q in zip(B['child'][i:j][::-1].tolist(),B['pa'][i:j][::-1].tolist(),B['pb'][i:j][::-1].tolist()):
        v=w[c]
        if v==0: continue
        w[c]=0.
        if q: w[p]+=v/2; w[q]+=v/2
        else: w[p]+=v
    return w
def rows(t): x=S[S['tick']==t]; _,i=np.unique(x['id'],return_index=True); return x[i]
allD=[]; own=[]
for t in T:
    x,y=rows(t),rows(t+L)
    if not len(x) or not len(y): print(t,'no rows'); continue
    w=back_to(y,t)[x['id']]           # descendants alive (itself too) at the end
    grown=(x['nodes']>=3)&(x['place']<4); fam=up(x['id'],t-back)
    isf=ISF[x['id']]
    def D(m):
        "descendants per grown member minus those of grown others in the same cells, weighted with the members; also with others of like age, place and size only"
        m=m&grown; o=grown&~m; n=np.bincount(x['cell'][m],minlength=2600); no=np.bincount(x['cell'][o],minlength=2600); so=np.bincount(x['cell'][o],w[o],minlength=2600)
        u=(n>0)&(no>0); 
        if n[u].sum()<30: return None
        k=m&u[x['cell']]; e=(so[u]/no[u]*n[u]).sum()/n[u].sum(); return w[k].mean()-e, m.sum(), w[k].mean(), e, u.sum(), w[m].sum()/m.sum()
    r=D(isf); res=[]
    for f in np.unique(fam[grown]):
        m=fam==f
        if (m&grown).sum()<40 or (m&isf).sum()>.5*m.sum(): continue
        q=D(m); 
        if q: res.append(q[0]); allD.append(q[0])
    res=np.array(res)
    if r: own.append(r[0]); print(f"{t}-{t+L}: family {r[1]} grown in {r[4]} shared cells: descendants {r[2]:.2f} against {r[3]:.2f}, difference {r[0]:+.2f} | {len(res)} other families of 40+: mean {res.mean():+.2f}, sd {res.std():.2f}, as low {(res<=r[0]).mean():.2f}")
    else: print(t,'family too small',(isf&grown).sum())
allD=np.array(allD); own=np.array(own); print(f"all windows: other families {len(allD)}: mean {allD.mean():+.2f} sd {allD.std():.2f} 5..95 % {np.percentile(allD,[5,95]).round(2)}; the family over its whole life: mean {own.mean():+.2f}")
