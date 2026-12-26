# Second route to two statements of the wave study: is group B kin of the fast body of wave A's test group (steer.md) or not (who.md)?
# and how narrow is the queue for births? Reads the raw birth records of wave_who only. Usage: an_refute_kin.py DIR kin ID ID... | queue
import sys,glob,numpy as np
F='<f4'; G=[('t9',F,9),('w0',F,8),('w1',F,8),('nodes','u1'),('cls','u1'),('loci','u1'),('pad','u1')]
R=np.dtype([('tick','<u4'),('child','<u4'),('pa','<u4'),('pb','<u4'),('gen','<u4'),('cell','<u2'),('kind','u1'),('ok','u1'),('ma',F),('mb',F),('c',G),('a',G),('b',G),('x',G)])
B=np.concatenate([np.fromfile(f,R) for f in sorted(glob.glob(sys.argv[1]+'/births_*.bin'))])
at={int(c):i for i,c in enumerate(B['child'])}
def par(i):
    r=B[at[i]]; return [int(p) for p in (r['pa'],r['pb']) if p>0]
def anc(i):
    seen={}; st=[(i,0)]
    seen[i]=0; q=[i]
    while q:
        n=[]
        for j in q:
            if j in at:
                for p in par(j):
                    if p not in seen: seen[p]=seen[j]+1; n.append(p)
        q=n
    return seen
def share(i,f,memo):
    "expected part of the genes of i that come from body f"
    st=[i]
    while st:
        j=st[-1]
        if j in memo: st.pop(); continue
        if j==f: memo[j]=1.; continue
        if j<f or j not in at: memo[j]=0.; continue
        p=par(j); m=[q for q in p if q not in memo]
        if m: st+=m
        else: memo[j]=sum(memo[q] for q in p)/len(p)
    return memo[i]
if sys.argv[2]=='kin':
    ids=[int(x) for x in sys.argv[3:]]
    A={i:anc(i) for i in ids}
    for i in ids:
        r=B[at[i]] if i in at else None
        if r is None: print(i,'not born in the record'); continue
        c=r['c']; print(f"{i}: born {r['tick']} cell {r['cell']} gen {r['gen']} parts {c['nodes']} muscle {c['t9'][0]:.4f} nerve {c['t9'][1]:.4f} drive row {np.round(c['w0'],4)} turn row {np.round(c['w1'],3)} ancestors {len(A[i])}")
    for a in range(len(ids)):
        for b in range(a+1,len(ids)):
            i,j=ids[a],ids[b]; com=set(A[i])&set(A[j]); y=[k for k in com if k in at]
            if not y: print(i,j,'no common ancestor in the record'); continue
            k=max(y); r=B[at[k]]; 
            print(f"{i} and {j}: {len(y)} common ancestors, youngest {k} born {r['tick']} (cell {r['cell']}); part of genes from it: {share(i,k,{}):.3f} and {share(j,k,{}):.3f}; direct descent {i in A[j] or j in A[i]}")
if sys.argv[2]=='mark':
    # who carries the stroke weights 0.0888 / 0.1202 : first birth with them, and how the carriers go on
    c=B['c']['w0']; tol=float(sys.argv[3]) if len(sys.argv)>3 else 3e-4
    m=(np.abs(np.abs(c[:,2])-0.0888)<tol)&(np.abs(np.abs(c[:,5])-0.1202)<tol)
    print('births with both stroke weights:',m.sum()); 
    for r in B[m][:3]: print('  first', r['tick'],r['child'],'parents',r['pa'],r['pb'],'kind',r['kind'],'cell',r['cell'],np.round(r['c']['w0'],4),np.round(r['a']['w0'],4))
    for t in range(0,46000,4096):
        k=m&(B['tick']>t)&(B['tick']<=t+4096); print(t,k.sum(),'of',((B['tick']>t)&(B['tick']<=t+4096)).sum(),'with muscle',(k&(B['c']['t9'][:,0]>.02)).sum(),'and nerve',(k&(B['c']['t9'][:,0]>.02)&(B['c']['t9'][:,1]>1e-4)).sum())
if sys.argv[2]=='queue':
    for t in range(int(sys.argv[3]),int(sys.argv[4]),512):
        k=(B['tick']>t)&(B['tick']<=t+512); h=np.sort(np.bincount(B['cell'][k],minlength=2562))[::-1]; n=k.sum()
        # the same number of births thrown at random over the cells that had a birth in the 4,096 ticks around
        w=(B['tick']>t-2048)&(B['tick']<=t+2560); p=np.bincount(B['cell'][w],minlength=2562)/w.sum(); rnd=np.sort(np.random.default_rng(1).multinomial(n,p))[::-1]
        print(t,n,'births; cells with a birth',(h>0).sum(),'share of the 200 busiest %.2f'%(h[:200].sum()/n),'if drawn evenly over 4,608 ticks %.2f'%(rnd[:200].sum()/n),'middle half of cell numbers',np.percentile(B['cell'][k],[25,75]).astype(int))
