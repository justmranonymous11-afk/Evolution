# How far the strokes carry in 8 seconds: same stored state with and without the strokes of the bodies that stroke.
import sys,re,glob,numpy as np,pandas as pd
print('state | bodies | stroke size | swum way mm (median, 10..90, best) | end point apart from the still twin mm (median, 10..90, best) | up mm | own displacement with / without strokes, median mm | paid uJ per tick | cells changed')
for g in sys.argv[1:]:
    for f in sorted(glob.glob(g),key=lambda q:int(re.findall(r'(\d+)\.tsv',q)[0])):
        x=pd.read_csv(f,sep='\t'); n=len(x); x=x[x.lost.astype(int)==0]; q=lambda v:'%.2f, %.2f..%.2f, %.1f'%(*np.percentile(v*1000,[50,10,90]),(v*1000).max())
        if len(x): print(f"{f[4:-4]} | {len(x)} of {n} | {x.amp.median():.2f} | {q(x.path)} | {q(x.apart)} | {x.up.median()*1000:+.2f} | {x.go.median()*1000:.2f} / {x.go_still.median()*1000:.2f} | {(x.paid/256).median():.1f} | {(x.cells>0).sum()}")
