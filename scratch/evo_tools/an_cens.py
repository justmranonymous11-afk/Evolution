import sys,csv,collections,math
def rd(p):
    with open(p) as f:
        r=csv.DictReader(f,delimiter='\t'); return [ {k:(v if k=='ghash' else float(v)) for k,v in d.items()} for d in r]
def q(v,ps=(.1,.5,.9)):
    v=sorted(v); return [round(v[min(len(v)-1,int(p*len(v)))],4) for p in ps] if v else []
for p in sys.argv[1:]:
    R=rd(p); n=len(R); print('==',p,n)
    wet=[r for r in R if r['land']==0 and r['depth']>0]
    c=collections.OrderedDict()
    A=wet; c['wet']=A
    A=[r for r in A if r['gnodes']>=3]; c['graph>=3 nodes']=A
    A=[r for r in A if r['nodes']>=3]; c['grown>=3']=A
    A=[r for r in A if r['anch']==0]; c['not anchored']=A
    A=[r for r in A if r['muscle']>0.02]; c['muscle>.02']=A
    A=[r for r in A if r['neural']>1e-4]; c['neural>1e-4']=A
    A=[r for r in A if r['w0']>1e-4]; c['drive weights']=A
    A=[r for r in A if r['amp']>0.02]; c['CPG amp>.02 now']=A
    A=[r for r in A if r['fv']>0.05]; c['body gives fv>.05']=A
    A=[r for r in A if r['v']>0.05]; c['solo v>.05']=A
    print(' cumulative chain:', ' | '.join(f'{k} {len(v)}' for k,v in c.items()))
    ind={'graph>=3':lambda r:r['gnodes']>=3,'unanch':lambda r:r['anch']==0,'muscle>0':lambda r:r['muscle']>0,'m>.02':lambda r:r['muscle']>.02,'m>=.08':lambda r:r['muscle']>=.08,'neural>1e-4':lambda r:r['neural']>1e-4,'n>.02':lambda r:r['neural']>.02,'w0':lambda r:r['w0']>1e-4,'m&n':lambda r:r['muscle']>.02 and r['neural']>1e-4,'m&g3':lambda r:r['muscle']>.02 and r['gnodes']>=3,'n&g3':lambda r:r['neural']>1e-4 and r['gnodes']>=3,'m&n&g3':lambda r:r['muscle']>.02 and r['neural']>1e-4 and r['gnodes']>=3,'gut>.02':lambda r:r['gut']>.02,'photo>.05':lambda r:r['photo']>.05}
    print(' independent:', ' | '.join(f'{k} {sum(map(f,wet))/max(1,len(wet)):.4f}' for k,f in ind.items()))
    m=sum(r['muscle']>.02 for r in wet)/len(wet); nn=sum(r['neural']>1e-4 for r in wet)/len(wet); print(f'  m*n expected if independent {m*nn:.4f}')
    V=sorted(R,key=lambda r:-r['v']); print(' top solo v:',[ (round(r['v'],3),int(r['nodes']),round(r['muscle'],3),round(r['neural'],3),round(r['z'],2),int(r['cohort'])) for r in V[:8]])
    for t in (.05,.2,.5,1,3): print(f'  v>{t}: {sum(r["v"]>t for r in R)} genomes {len(set(r["ghash"] for r in R if r["v"]>t))} in cohort {sum(r["v"]>t and r["cohort"] for r in R)};  forced fv>{t}: {sum(r["fv"]>t for r in R)} genomes {len(set(r["ghash"] for r in R if r["fv"]>t))}')
    F=sorted(R,key=lambda r:-r['fv']); print(' top forced v:',[ (round(r['fv'],2),round(r['fnet'],2),int(r['nodes']),round(r['muscle'],3),round(r['neural'],3),round(r['fatp'],1),round(r['z'],2)) for r in F[:8]])
    print(' gen q10/50/90',q([r['gen'] for r in R]),'max',max(r['gen'] for r in R),' age',q([r['age'] for r in R]),' distinct genomes',len(set(r['ghash'] for r in R)),' top genome share',collections.Counter(r['ghash'] for r in R).most_common(1)[0][1]/n,' loci',q([r['loci'] for r in R]))
    print(' nodes',q([r['nodes'] for r in R]),' photo',q([r['photo'] for r in R]),' gut',q([r['gut'] for r in R]),' muscle',q([r['muscle'] for r in R],(.5,.9,.99)),' bed z<.25:',sum(r['z']<.25 for r in wet)/len(wet),' anch',sum(r['anch'] for r in R)/n, 'mature', sum(r['biomass']>=48+2*(r['nodes']-1) and r['atp']>=20000 for r in R)/n)
