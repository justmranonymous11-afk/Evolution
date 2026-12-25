import sys,pandas as pd,numpy as np
# treated minus untouched muscular bodies, each against itself in the base world
b=pd.read_csv(sys.argv[1],sep='\t').set_index('id')
F=(('income',lambda x:(x.fixed+x.ing)-(x.fixed_b+x.ing_b)),('ing',lambda x:x.ing-x.ing_b),('burnt',lambda x:x.ox-x.ox_b),('births',lambda x:x.births-x.births_b),('alive',lambda x:x.alive-x.alive_b),('height',lambda x:x.zm-x.zm_b),('cells',lambda x:x.cells-x.cells_b))
for f in sys.argv[2:]:
    a=pd.read_csv(f,sep='\t').set_index('id'); j=a.join(b,rsuffix='_b'); j=j[(j.muscle>.02)&(j.nodes>1)]
    for g in (1,0):
        y=j[j.bed0==g]; T=y[y.treated==1]; U=y[y.treated==0]; v=T.act/(T.ticks/32)
        if len(T)<10: continue
        print(f,'BED' if g else 'WATER','n %d/%d speed med %.4f path %.3f m paid/tick %.0f base income %.1f births %.3f'%(len(T),len(U),v.median(),T.act.mean(),T.paid.sum()/T.ticks.sum(),(T.fixed_b+T.ing_b).mean(),T.births_b.mean()))
        print('    '+' | '.join('%s %+.3f se %.3f'%(c,k(T).mean()-k(U).mean(),(k(T).var()/len(T)+k(U).var()/len(U))**.5) for c,k in F))
