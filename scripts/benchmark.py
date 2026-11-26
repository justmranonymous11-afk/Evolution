"""Measure CPU consumption of the release simulator with the actual evolved load."""
import argparse
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from server_evidence import ROOT, SERVER, port

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ROOT/'artifacts');out=p.parse_args().out
    with tempfile.TemporaryDirectory(prefix='genesis-throughput-') as t:
        start=time.monotonic()
        proc=subprocess.Popen([SERVER,'--db',Path(t)/'bench.sqlite','--bind',f'127.0.0.1:{port()}','--bootstrap',out/'qa_checkpoints/canonical-200k.gnsz',
                '--ticks-per-second','0','--until-tick','300000'],stdout=subprocess.DEVNULL)
        _,status,usage=os.wait4(proc.pid,0);proc.returncode=os.waitstatus_to_exitcode(status)
        assert proc.returncode==0
        wall=time.monotonic()-start;cpu=usage.ru_utime+usage.ru_stime
        (out/'performance.json').write_text(json.dumps(dict(ticks=100000,wall_seconds=wall,cpu_seconds=cpu,
            ticks_per_second=100000/wall,core_ms_per_tick=1000*cpu/100000,
            max_rss_bytes=usage.ru_maxrss*1024,load='actual evolved world, including persistence and startup',saturation_fixture=False),indent=2))
if __name__=='__main__':main()
