# What drives the command of the bodies that stroke: size of each term of the drive, per window.
import sys,os,glob,numpy as np,pandas as pd
from an_who import *
from an_who2 import K,M,load
N=['constant','hunger','light left-right','light smoothed','sound left-right','smell','contact','strain']
def main(d,wins):
    D=pd.concat([pd.read_csv(f,sep='\t',header=None) for f in sorted(glob.glob(d+'/drive_*.tsv')) if os.path.getsize(f)>10]); D.columns=['tick','id']+['c%d'%i for i in range(8)]+['lat','a0']+['w%d'%i for i in range(8)]; C=['c%d'%i for i in range(8)]
    B,F,s=load(d); fam,_,_=lineage(B,K); D['fam']=[fam.get(int(i),-1) for i in D.id]
    for w in wins:
        lo,hi=map(int,w.split('-')); q=D[(D.tick>=lo)&(D.tick<hi)]
        if not len(q): continue
        big=np.abs(q[C].values).argmax(1); g=q[q.groupby('id').id.transform('size')>=3]; v=g[C]-g.groupby('id')[C].transform('mean')
        print(f"{w}: {len(q)} rows of {q.id.nunique()} bodies | families {q.fam.value_counts().head(3).to_dict()}\n   largest term:",{N[k]:round(float((big==k).mean()),2) for k in range(8) if (big==k).mean()>.01},'\n   mean of the terms:',{n:float(x) for n,x in zip(N,q[C].mean().round(3))},'memory',round(q.lat.mean(),4),'| command positive in %.2f'%(q.a0>0).mean())
        if len(g): print('   sd of the terms in the life of a body:',{n:float(x) for n,x in zip(N,((v**2).mean()**.5).round(4))},'| command: sd in a life %.3f, sd between bodies %.3f'%(((g.a0-g.groupby('id').a0.transform('mean'))**2).mean()**.5,q.a0.std()))
main(sys.argv[1],sys.argv[2:])
