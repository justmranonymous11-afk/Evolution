# Account of the bodies that stroke (as the series counts them), by full rows of 512 ticks, and the length of a generation.
import sys,numpy as np,pandas as pd
from an_who import *
from an_who2 import K,M,load
from an_who3 import rows
def account(d,T):
    B,F,s=load(d); full=np.unique(s['tick'][(s['flag']&8)>0]); born=dict(zip(B['child'].tolist(),B['tick'].tolist()))
    print('window | strokers start -> end | newborn that stroke; bodies that began to stroke; back from spores | gone: starved or into spores, other death; stopped stroking but alive | of those that stopped: command fell, on land or anchored, genes changed')
    for t1,t2 in zip(T[:-1],T[1:]):
        c=dict(new=0,beg=0,back=0,hung=0,oth=0,stop=0,a0=0,pl=0); n1=n2=None
        for t in full[(full>=t1)&(full<t2)]:
            x=rows(s,t); u=full[full>t][0]; y=rows(s,u); sx={int(i) for i in x['id'][(x['flag']&1)>0]}; sy={int(i) for i in y['id'][(y['flag']&1)>0]}; ax=set(x['id'].tolist()); ay={int(r['id']):r for r in y}
            n1=len(sx) if n1 is None else n1; n2=len(sy); f=F[(F.tick>t)&(F.tick<=u)].set_index('id').fate; f=f[~f.index.duplicated(keep='last')]
            for i in sy-sx:
                if i in ax: c['beg']+=1
                elif born.get(i,0)>t: c['new']+=1
                else: c['back']+=1
            for i in sx-sy:
                if i in ay: c['stop']+=1; r=ay[i]; c['pl' if r['place']>=3 else 'a0']+=1
                elif f.get(i,1) in (2,10): c['hung']+=1
                else: c['oth']+=1
        print(f"{t1}-{t2} | {n1} -> {n2} | {c['new']}; {c['beg']}; {c['back']} | {c['hung']}, {c['oth']}; {c['stop']} | {c['a0']}, {c['pl']} | check {n1+c['new']+c['beg']+c['back']-c['hung']-c['oth']-c['stop']-n2}")
def gen(d,T):
    B,F,s=load(d); born=dict(zip(B['child'].tolist(),B['tick'].tolist()))
    for t1,t2 in zip(T[:-1],T[1:]):
        m=(B['tick']>t1)&(B['tick']<=t2); r={}
        for n,f in (('group',lambda q:K(q)),('others grown',lambda q:((q&1)>0)&~K(q))):
            a=[int(t)-born[int(p)] for t,p in zip(B['tick'][m&f(B['a']['cls'])],B['pa'][m&f(B['a']['cls'])]) if int(p) in born]+[int(t)-born[int(p)] for t,p in zip(B['tick'][m&f(B['b']['cls'])&(B['pb']>0)],B['pb'][m&f(B['b']['cls'])&(B['pb']>0)]) if int(p) in born]
            r[n]=(len(a),np.mean(a),np.std(a)/max(len(a),1)**.5) if a else None
        two=m&(B['pb']>0); k=m&(K(B['a']['cls'])|(K(B['b']['cls'])&(B['pb']>0))); mut=B['kind']>0; ch=K(B['c']['cls'])
        print(f"{t1}-{t2} age of the parent at a birth (ticks):",{n:'%d births %.0f +- %.0f'%v for n,v in r.items() if v},f"| births with a parent of the group {k.sum()}, two parents {(k&two).sum()}, child keeps all parts {(k&ch).sum()}; one parent only: {(k&~two).sum()}, lost {(k&~two&~ch).sum()}; both parents of the group {(two&K(B['a']['cls'])&K(B['b']['cls'])).sum()}, lost {(two&K(B['a']['cls'])&K(B['b']['cls'])&~ch).sum()}; one of two {(two&(K(B['a']['cls'])^K(B['b']['cls']))).sum()}, lost {(two&(K(B['a']['cls'])^K(B['b']['cls']))&~ch).sum()} | births without such a parent {(m&~k).sum()}, new {(m&~k&ch).sum()}")
{'account':account,'gen':gen}[sys.argv[1]](sys.argv[2],[int(q) for q in sys.argv[3:]])
