# Strong strokes against none, by density, muscle and family. Reads 'wave_refute strokes'; a second word shows the named swimmers of B.
import sys; sys.path.insert(0,'/tmp/claude-0/s/649938565476/scratchpad/wt/wave/scratch/evo_tools')
from an_refute import *
import warnings; warnings.filterwarnings('ignore')
ids=[117491,118460,118869,119407,119961,120084,120228,121078,121161,121209,121618,121745,122285,122734,122744,122869,123039,123360,123622,123833,123960,124386,124439,125037,125357,125610]
f=sys.argv[1]; d=pd.read_csv(f,sep='\t'); t=d.t.max(); a,b=pair(d,t,None); k=pd.Series(fam(a.kin),index=a.index); inc=lambda z:z.fixed+z.ing
def show(n,q):
    if q.sum()<5: return
    x,y,c,g=a[q],b[q],a.cell[q],k[q]
    print(f'{n}: n {q.sum()} cells {c.nunique()} families {g.nunique()} paid {(x.paid/x.n).median():.0f} dens {x.dens.median():.0f}'); 
    line('income',inc(x)-inc(y),c,g,inc(y).mean()); line('income per 1000 ticks alive',1000*(inc(x)/x.n-inc(y)/y.n),c,g,(1000*inc(y)/y.n).mean()); line('burnt per 1000 ticks',1000*(x.burnt/x.n-y.burnt/y.n),c,g,(1000*y.burnt/y.n).mean()); line('young',x.births-y.births,c,g,y.births.mean()); line('alive',x.alive-y.alive,c,g,y.alive.mean()); line('light',x.light-y.light,c,g,y.light.mean()); m=(x.nmid>8)&(y.nmid>8); line('rise mm/s',1000*(x.vmid-y.vmid)[m],c[m],g[m],1000*y.vmid[m].mean())
if len(sys.argv)>2: show('the 26 swimmers of B',pd.Series(a.index.isin(ids),index=a.index))
mid=a.place==2
for lo,hi in ((0,1027),(1027,1040),(1040,1060),(1060,2000)): show(f'mid-water, density {lo}-{hi}, muscle over 0.08',mid&(a.dens>=lo)&(a.dens<hi)&(a.muscle>.08))
for lo,hi in ((0,1027),(1027,1040),(1040,1060),(1060,2000)): show(f'mid-water, density {lo}-{hi}, muscle 0.02 to 0.08',mid&(a.dens>=lo)&(a.dens<hi)&(a.muscle<=.08))
# families by gain: how many families gain and how many lose, families of 15 and more in mid-water
q=mid; z=pd.DataFrame(dict(k=k[q],g=(inc(a)-inc(b))[q],y=inc(b)[q],r=1000*(a.vmid-b.vmid)[q],m=a.muscle[q],d=a.dens[q],c=a.cell[q])).groupby('k').agg(n=('g','size'),cells=('c','nunique'),gain=('g','mean'),base=('y','mean'),rise=('r','mean'),muscle=('m','median'),dens=('d','median')); z=z[z.n>=15]; z['pct']=100*z.gain/z.base; print(z.sort_values('pct').round(3).to_string()); print('families that gain',(z.gain>0).sum(),'lose',(z.gain<0).sum(),' correlation of gain with rise %.2f'%np.corrcoef(z.pct,z.rise)[0,1])
