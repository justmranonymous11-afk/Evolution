"""Read-only cross-checks of the packaged DB and the scientific lab endpoints."""
import argparse
import json
import sqlite3
import tempfile
from pathlib import Path
from server_evidence import ROOT, daemon, read

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ROOT/'artifacts');args=p.parse_args()
    out=args.out.absolute()
    with tempfile.TemporaryDirectory(prefix='genesis-lab-') as t:
        folder=Path(t)
        with sqlite3.connect(f"file:{(out/'canonical.sqlite').as_posix()}?mode=ro",uri=True) as src,sqlite3.connect(folder/'lab.sqlite') as dst:
            src.backup(dst)
        with daemon(folder,folder/'lab.sqlite','--ticks-per-second',64,qa_dir=out/'qa_checkpoints') as (proc,origin):
            pre=read(origin+'/api/history/0/200000')['hash']
            q=read(origin+'/api/lab/ancestry?world=0&ancestor_tick=0&present_tick=200000&steps=8000')
            after=read(origin+'/api/history/0/200000')['hash']
            assert pre==after and all(v==0 for v in q['atomic_drift'])
            assert all(a+b==2+c for a,b,c in zip(q['end_counts'],q['cohort_deaths'],q['descendant_births']))
            assert q['ancestry']['relationship'] in ('pairwise MRCA','observed ancestor of one selected present organism','historical genotype competition')
            assert len(q['founder_ids'])==2
            index=read(origin+'/api/timeline/0/199000')
            assert 0<index['tick']<=199000 and len(index['elevation_mm'])==2562
            t=read(origin+'/api/site/0/'+str(index['tick'])+'/50')
            assert abs(index['temperature_centikelvin'][50]/100-t['temperature_k'])<=0.005001
            q.update(tested=True,canonical_persisted_hash=after,timeline_tick=index['tick'],quantized_timeline_verified=True)
            (out/'ancestry.json').write_text(json.dumps(q,indent=2))
            print('Historical ancestry, private cohort accounting and quantized globe verified')
if __name__=='__main__':main()
