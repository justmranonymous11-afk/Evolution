import sys,pandas as pd,numpy as np
# reach.tsv: what real muscle + full nerve gives (vm path, nm net), amplitude 1 (v1,n1), who is near neutral, who can bite
for f in sys.argv[1:]:
    d=pd.read_csv(f,sep='\t'); print('##',f,len(d))
    p=d[d.v1>0]; q=lambda x:np.percentile(x,[10,50,90]).round(2)
    print(' probed muscular free bodies',len(p),'muscle q',np.percentile(p.muscle,[10,50,90]).round(3),'nerve>1e-4',(p.neural>1e-4).sum())
    print('  amplitude 1 (ignores muscle and nerve): path v',q(p.v1),'net',q(p.n1),'path>3 %.3f net>3 %.3f'%((p.v1>3).mean(),(p.n1>3).mean()))
    print('  own muscle + nerve .12 + full command:  path v',q(p.vm),'net',q(p.nm),'path>3 %.3f net>3 %.3f'%((p.vm>3).mean(),(p.nm>3).mean()))
    s=p[p.neural>1e-4]; 
    if len(s): print('  own muscle + own nerve + full command: n',len(s),'path v',q(s.va),'net',q(s.na),'path>3',(s.va>3).sum())
    d["bed"]=(d.z<.05).astype(int); m=d[(d.nodes>1)&(d.anch==0)]; off=m[m.bed==0]
    for nm,x in (('all free multicellular',m),('on bed',m[m.bed==1]),('off bed',off),('muscular',m[m.muscle>.02])):
        v=x.vterm.abs(); print('  |passive rise/sink speed| %-22s n %5d q %s cm/s; <1.0 cm/s: %.3f <0.3: %.3f; heavier than water %.2f'%(nm,len(x),np.percentile(v*100,[10,50,90]).round(2),(v<.01).mean(),(v<.003).mean(),(x.vterm<0).mean()))
    top=off[off.depth<.25]; print('  off bed',len(off),'within .25 m of surface',len(top))
    g=d[(d.gut>=.06)&(d.muscle>=.04)&(d.neural>1e-4)]; g2=d[(d.gut>=.06)&(d.muscle>=.04)]
    print('  gut>=.06 & muscle>=.04:',len(g2),' + nerve',len(g),' + any bite weight',(g.w2>1e-4).sum(),' + bite command>.02 now',(g.a2>.02).sum(),'| whole pop: bite weight',(d.w2>1e-4).sum(),'a2>.02',(d.a2>.02).sum())
