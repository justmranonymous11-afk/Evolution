# Reads the output of wave_who follow: who the strokers were, how carriers come and go, how a group ended.
import sys,glob,numpy as np,pandas as pd
F4='<f4'
G=[('muscle',F4),('neural',F4),('gut',F4),('photo',F4),('adh',F4),('lipid',F4),('mineral',F4),('amp',F4),('act0',F4),('w0',F4,8),('w1',F4,8),('nodes','u1'),('cls','u1'),('loci','u1'),('pad','u1')]
BIRTH=np.dtype([('tick','<u4'),('child','<u4'),('pa','<u4'),('pb','<u4'),('gen','<u4'),('cell','<u2'),('kind','u1'),('ok','u1'),('ma',F4),('mb',F4),('c',G),('a',G),('b',G),('x',G)])
SNAP=np.dtype([('tick','<u4'),('id','<u4'),('age','<u4'),('cell','<u2'),('nodes','u1'),('place','u1'),('cls','u1'),('flag','u1'),('n','<u2')]+[(k,F4) for k in
 'x y z depth bio atp sen damage rho r muscle neural fixed ing ox amp a0 a1 res ampm a0m a0sd a1m path paid'.split()]+[(k,'<u2') for k in ('on','strokes','denied','neg')])
ENV=np.dtype([('tick','<u4'),('cell','<u4')]+[(k,F4) for k in 'elev sea temp par u v np o2 co2 n food'.split()])
KIND=['none','weights','nerve switch','gene copied','gene lost','surface','pigment/plan']
PLACE=['surface','bed','mid-water','anchored','land']
CAUSE={1:'unknown',2:'spore',3:'out of spore',4:'genes changed in life',10:'hunger',11:'heat/cold',12:'no oxygen',13:'dried',14:'broken',15:'eaten',16:'infection',17:'age',18:'poison',19:'radiation',20:'autoimmune',99:'newborn gone at once'}
def cat(d,k,t):
    fs=sorted(glob.glob(f'{d}/{k}_*.bin')); return np.concatenate([np.fromfile(f,t) for f in fs]) if fs else np.zeros(0,t)
def births(d): return cat(d,'births',BIRTH)
def snaps(d): return cat(d,'snap',SNAP)
def env(d): return cat(d,'env',ENV)
def fates(d): return pd.concat([pd.read_csv(f,sep='\t',header=None,names='tick id fate birth cell nodes bio sen atp anch land cls stroke'.split()) for f in sorted(glob.glob(f'{d}/fates_*.tsv')) if glob.glob(f.replace('fates_','births_').replace('.tsv','.bin'))],ignore_index=True)

def dedupe(a):
    k=a['tick'].astype(np.uint64)<<32|a['id']; _,i=np.unique(k,return_index=True); return a[np.sort(i)]
def carrier(c): return (c&32)>0
def lineage(B,K=lambda c:(c&32)>0):
    """Families: carrier with no carrier parent starts one; with two carrier parents the larger older family (lower number) is kept and 'mixed' is counted."""
    c,a,b=K(B['c']['cls']),K(B['a']['cls'])&(B['pa']>0),K(B['b']['cls'])&(B['pb']>0)
    fam={}; org={}; mixed=0
    for i in np.flatnonzero(c):
        f=[fam.get(int(p)) for p,k in ((B['pa'][i],a[i]),(B['pb'][i],b[i])) if k]; f=[x for x in f if x is not None]
        ch=int(B['child'][i])
        if not f: fam[ch]=ch; org[ch]=i
        else:
            fam[ch]=min(f); mixed+=len(set(f))>1
    return fam,org,mixed
def head(d,ticks):
    "Who the strokers were: against all grown free bodies in the sea, and against bodies with muscle that do not stroke."
    s=dedupe(snaps(d)); B=births(d); fam,_,_=lineage(B); E=env(d)
    for t in ticks:
        x=s[s['tick']==t]
        if not len(x): continue
        st=x['flag']&1>0; free=(x['nodes']>=3)&(x['place']<3); mus=free&(x['muscle']>.02)&~st
        ids=x['id'][st]; f=pd.Series([fam.get(int(i),-1) for i in ids]).value_counts()
        cells=pd.Series(x['cell'][st]).value_counts()
        print(f"\n## {d} tick {t}: bodies {len(x)} strokers {st.sum()} carriers {carrier(x['cls']).sum()} strokers that are carriers {(st&carrier(x['cls'])).sum()} | families {len(f)} largest {dict(f.head(5))} | cells {len(cells)} largest {dict(cells.head(5))}")
        e=E[E['tick']==t]; e=e[np.argsort(e['cell'])]
        cols={'parts':x['nodes'],'muscle':x['muscle'],'nerve':x['neural'],'density':x['rho'],'age':x['age'],'carbon':x['bio'],'old (0..1)':x['sen'],'reserve':x['res'],'water below':x['z'],'water above':x['depth'],'stroke size':x['ampm'],'command':x['a0m'],'command sd in time':x['a0sd'],'turn':x['a1m'],'speed mm/s':x['path']/np.maximum(x['n'],1)*32*1000,'paid uJ/tick':x['paid']/np.maximum(x['n'],1),'cell temp C':e['temp'][x['cell']]-273.15,'cell light':e['par'][x['cell']],'cell depth':e['sea'][x['cell']]-e['elev'][x['cell']],'bodies in cell':e['n'][x['cell']],'nutrient':e['np'][x['cell']]}
        for k,v in cols.items():
            q=lambda m:'%9.3g [%.3g..%.3g]'%tuple(np.percentile(v[m],[50,10,90])) if m.sum() else '-'
            print(f"  {k:20s} strokers {q(st):32s} muscle, no stroke {q(mus):32s} free grown {q(free):32s}")
        for n,m in (('strokers',st),('muscle no stroke',mus),('free grown',free)):
            p=np.bincount(x['place'][m],minlength=5)/max(m.sum(),1); print('  place %-17s'%n,' '.join('%s %.0f%%'%(PLACE[i],100*p[i]) for i in range(5)), '| constant command (sd<0.05) %.0f%%'%(100*(x['a0sd'][m]<.05).mean()) if n=='strokers' else '')
if __name__=='__main__' and sys.argv[1]=='head': head(sys.argv[2],[int(t) for t in sys.argv[3:]])
