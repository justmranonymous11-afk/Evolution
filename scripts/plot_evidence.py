"""Plot measured deep-time ice power and paired productivity from the frozen runs."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import periodogram

ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ROOT/'artifacts');out=p.parse_args().out
deep=json.loads((out/'deep_time.json').read_text());main=json.loads((out/'evolution_proof.json').read_text())
rows=deep['samples'][len(deep['samples'])//5:]
ice=np.array([r['ice_umol'] for r in rows],dtype=float)
step=rows[1]['orbital_year']-rows[0]['orbital_year']
frequency,power=periodogram(ice,fs=1./step,window='hann',detrend='linear')
select=(frequency>=1/65000)&(frequency<=1/14000)
fig,axes=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
ax=axes[0];ax.plot(1/frequency[select]/1000,power[select],lw=1,color='#1d5a70')
ax.set_yscale('log');ax.set(xlim=(14,65),xlabel='Period (thousand orbital years)',ylabel='Ice-volume power (µmol² · orbital year)',title='Annual ice inventory')
for period in [23,41]:
    ax.axvline(period,ls='--',color='#77513a',lw=1)
    ax.text(period+.8,.96,f'{period} kyr',transform=ax.get_xaxis_transform(),va='top',fontsize=9)
ax=axes[1]
for name,label,color,style in [('control','Untouched twin','#1d5a70','o-'),('impact','Impact twin','#9b4c16','s--')]:
    s=main['cataclysm'][name]['series'][::8]
    days=np.array([(q['tick']-s[0]['tick'])/16384 for q in s])
    npp=np.array([q['gross_fixed']-q['autotrophic_respired'] for q in s])
    ax.plot(days[1:],np.diff(npp),style,label=label,color=color,ms=3,lw=1.5)
ax.axhline(0,color='0.48',lw=.6)
ax.set(xlabel='Model days since intervention',ylabel='Net primary production (µmol C per day)',title='Impact and control from tick 200,000')
ax.legend(frameon=False)
for ax in axes:
    ax.spines[['right','top']].set_visible(False)
    ax.grid(axis='y',alpha=.18)
fig.savefig(out/'scientific_diagnostics.png',dpi=170)
plt.close(fig)
