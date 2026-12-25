import sys,numpy as np,pandas as pd
for x in sys.argv[1:]:
    L=pd.read_csv(f'out/{x}L.life.tsv',sep='\t').set_index('id'); B=pd.read_csv(f'out/{x}L.births.tsv',sep='\t'); t0=L['first'].min(); T=L['last'].max()-t0
    par={int(c):(int(a),int(b)) for c,a,b in zip(B.child,B.pa,B.pb)}
    res=set(L.index[L['first']==t0]); alive=[i for i in L.index if L.fate[i]==0]
    cell0=L.cell.to_dict(); n=len(alive); con={}; ext=0.
    memo={}
    def anc(i):
        if i in res: return {i:1.}
        if i in memo: return memo[i]
        if i not in par: return {-1:1.}
        a,b=par[i]; r={}
        ps=[(a,.5),(b,.5)] if b else [(a,1.)]
        for p,w in ps:
            for k,v in anc(p).items(): r[k]=r.get(k,0)+w*v
        memo[i]=r; return r
    for i in alive:
        for k,v in anc(i).items(): con[k]=con.get(k,0)+v
    ext=con.pop(-1,0); tot=sum(con.values()); N=len(res)
    c=np.array([con.get(i,0)/tot for i in res]); p0=1/N
    Fi=((c-p0)**2).sum()
    C={}; n0={}
    for i,v in zip(res,c): k=cell0[i]; C[k]=C.get(k,0)+v; n0[k]=n0.get(k,0)+p0
    Fc=sum((C[k]-n0[k])**2 for k in C)
    # blocks of 10 consecutive occupied cells
    ks=sorted(C); Bk={}; b0={}
    for j,k in enumerate(ks): Bk[j//10]=Bk.get(j//10,0)+C[k]; b0[j//10]=b0.get(j//10,0)+n0[k]
    print(x,'T',T,'alive',n,'from bank',round(ext),'residents with descendants or self alive',(c>0).mean(),'F individual',Fi,'F cell markers',Fc,'F cell-block markers',sum((Bk[j]-b0[j])**2 for j in Bk),'cells losing >90% of share (weighted by start share)',sum(n0[k] for k in C if C[k]<.1*n0[k]))
    print('  => Ne per 1000 ticks: individual-random %.0f, cell-clustered %.0f, in start cells %d'%(T/1000/Fi,T/1000/Fc,len(C)))
