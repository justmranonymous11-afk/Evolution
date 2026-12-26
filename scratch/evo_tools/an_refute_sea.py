# Turn in the real sea against the turn of the single body, without and with weight: TURN_TABLE EYE_TABLE.
import pandas as pd,numpy as np,sys
def go(tf,ef):
    t=pd.read_csv(tf,sep='\t'); t['key']=t.kin.astype(str)+'|'+t.nodes.astype(str)+'|'+t.dens.astype(str)+'|'+t.muscle.astype(str); d=pd.read_csv(ef,sep='\t'); d['key']=d.kin.astype(str)+'|'+d.nodes.astype(str)+'|'+d.dens.astype(str)+'|'+d.muscle.astype(str)
    d=d[d.n==d.n.max()]; a=d[d.right==1].set_index('id'); b=d[d.right==0].set_index('id'); i=a.index.intersection(b.index); s=pd.DataFrame(dict(key=a.key[i],sea=a.yaw[i]-b.yaw[i],place=a.place[i],cell=a.cell[i],bed=0)); s=s[s.place==2]
    t['yaw']=t.yaw_right-t.yaw_left; p=t.pivot_table(index='key',columns='g',values='yaw'); m=s.join(p,on='key',how='inner'); m=m.groupby('key').agg({'sea':'median',0.0:'first',9.81:'first'})
    sg=lambda x:np.sign(np.where(np.abs(x)>.2,x,0))
    print(ef,len(m),'plans found in both'); 
    for g in (0.0,9.81):
        q=(sg(m.sea)!=0)&(sg(m[g])!=0); print(f'  gravity {g}: plans that turn in both {q.sum()}, same direction as in the sea {(sg(m.sea)==sg(m[g]))[q].sum()}')
    print('  in the sea itself: right way',(m.sea<-.2).sum(),'none',(m.sea.abs()<=.2).sum(),'wrong',(m.sea>.2).sum())
go(sys.argv[1],sys.argv[2])
