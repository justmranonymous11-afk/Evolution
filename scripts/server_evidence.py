"""Live process-boundary diagnostics. Run through scripts/heavy after evolution."""
import argparse
import asyncio
import contextlib
import math
import json
from pathlib import Path
import signal
import socket
import sqlite3
import statistics
import struct
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
import tomllib
import zstandard
from blake3 import blake3
import websockets

ROOT = Path(__file__).resolve().parents[1]
SERVER = ROOT / 'target/release/world-server'
YEAR = 524288
RATE = 512
GATE = tomllib.loads((ROOT / "verification/gates.toml").read_text())["gate3"]

def read(url):
    with urllib.request.urlopen(url, timeout=10) as response:
        return json.load(response)

def port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]

@contextlib.contextmanager
def daemon(folder, db, *args, qa_dir):
    p = port()
    with open(folder / 'server.log', 'ab') as log:
        child = subprocess.Popen([SERVER, '--db', db, '--bind', f'127.0.0.1:{p}',
                                  '--checkpoints', qa_dir, *map(str,args)],
                                 cwd=ROOT, stdout=log, stderr=log)
        origin = f'http://127.0.0.1:{p}'
        try:
            for _ in range(600):
                if child.poll() is not None:
                    raise RuntimeError(f'server exited {child.returncode}: {(folder/"server.log").read_text()[-1800:]}')
                try:
                    read(origin+'/api/health')
                    break
                except OSError:
                    time.sleep(.05)
            else:
                raise RuntimeError('server failed readiness check')
            yield child, origin
        finally:
            if child.poll() is None:
                child.send_signal(signal.SIGINT)
                try: child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
                    raise RuntimeError("server failed to stop after SIGINT")
                if child.returncode != 0:
                    raise RuntimeError(f"server exited with status {child.returncode} during shutdown")

def wait_head(child, url, target, world=0):
    for _ in range(2400):
        head=next(r[2] for r in read(url+'/api/health')['worlds'] if r[0]==world)
        if head>=target:return head
        if child.poll() is not None:raise RuntimeError('premature server termination')
        time.sleep(.025)
    raise RuntimeError('target tick timeout')

def audit_catalog(origin):
    result = []
    names = set()
    for entry in read(origin + '/api/qa/checkpoints'):
        name = entry['name']
        assert name not in names
        names.add(name)
        with urllib.request.urlopen(origin + '/api/qa/checkpoints/' + name, timeout=15) as response:
            data = response.read()
            assert response.headers.get_content_type() == 'application/octet-stream'
        magic, version, size = struct.unpack_from('<4sIQ', data)
        assert magic == b'GNSC' and version >= 1 and 0 < size <= 256 * 1024**2
        raw = zstandard.ZstdDecompressor().decompress(data[48:], max_output_size=size, allow_extra_data=False)
        state = blake3(raw).hexdigest()
        file_hash = blake3(data).hexdigest()
        assert len(raw) == size and state == data[16:48].hex() == entry['state_blake3']
        assert file_hash == entry['file_blake3']
        result.append({'name':name, 'tick':entry['tick'], 'bytes':len(data),
                       'state_blake3':state, 'file_blake3':file_hash})
    assert result
    return result


def fork_trial(folder, qa):
    start = 200113
    target = start + 1200
    bootstrap = qa / 'canonical-200k.gnsz'
    with daemon(folder, folder/'post-forks.sqlite', '--bootstrap', bootstrap, '--ticks-per-second', 1024, qa_dir=qa) as (child, url):
        wait_head(child, url, start + 128)

        def post(name, scenario='identical'):
            payload = {'name':name, 'scenario':scenario, 'world':0, 'tick':start}
            request = urllib.request.Request(url+'/api/forks', data=json.dumps(payload).encode(),
                headers={'Content-Type':'application/json'}, method='POST')
            return read(request)['world']

        twins = [post('replay-a'), post('replay-b')]
        impacted = post('impact-http', 'impact')
        assert sorted(twins + [impacted]) == [1, 2, 3]
        try:
            post('one-too-many')
        except urllib.error.HTTPError as e:
            refusal = e.read().decode()
            assert e.code == 400 and 'limit' in refusal.lower()
        else:
            raise AssertionError('server accepted more than three custom worlds')
        for i in twins + [impacted]:
            wait_head(child, url, target, i)
        origins = [read(f'{url}/api/history/{i}/{start}')['hash'] for i in [0, *twins]]
        histories = [read(f'{url}/api/history/{i}/{target}') for i in [0, *twins, impacted]]
        hashes = [r['hash'] for r in histories]
        assert len(set(origins)) == 1 and len(set(hashes[:3])) == 1 and hashes[3] != hashes[0]
        assert all(r['tick'] == target for r in histories)
        assert len(read(url+'/api/health')['worlds']) == 4
        assert len({tuple(r['ledger']) for r in histories}) == 1
    with daemon(folder, folder/'post-reference.sqlite', '--bootstrap', bootstrap, '--ticks-per-second', 0, qa_dir=qa) as (child, url):
        wait_head(child, url, target)
        independent = read(f'{url}/api/history/0/{target}')['hash']
    assert independent == hashes[0]
    return {'fork_tick':start, 'checked_tick':target, 'fork_ids':twins+[impacted],
            'origin_hashes':origins, 'state_hashes':hashes, 'canonical_no_forks_hash':independent,
            'cap_refusal':refusal, 'identical_replay_pass':True, 'isolated_intervention_pass':True}


async def disk_replay(origin, old_tick):
    rate = GATE['slowmo_rate']
    point = await asyncio.to_thread(read, origin+f'/api/slowmo/0/{old_tick}')
    assert point['source'] == 'disk' and point['sample']['tick'] == old_tick
    uri = f'{origin.replace("http://","ws://")}/ws/replay?world=0&from={old_tick}&rate={rate}'
    frames = []
    async with websockets.connect(uri, compression=None, open_timeout=10) as ws:
        while len(frames) < 2 or frames[-1][0] - frames[0][0] < 6:
            now = json.loads(await asyncio.wait_for(ws.recv(), 3))
            arrived = time.monotonic()
            assert now['rate'] == rate and now['tick'] >= old_tick
            assert all(math.isfinite(now[k]) for k in ('par','temperature_k','sea_level_m'))
            frames.append((arrived, now))
    duration = frames[-1][0] - frames[0][0]
    offsets = [(b[1]['tick']-a[1]['tick']) for a,b in zip(frames,frames[1:])]
    measured = (frames[-1][1]['tick'] - frames[0][1]['tick']) / (duration * RATE)
    min_lag = min((row['live_tick'] - row['tick']) / RATE for _,row in frames)
    # Six seconds yields ~154 ticks. Allow two tick quantization errors plus
    # 100 ms of end-to-end scheduling jitter. A live-head jump exceeds the bound.
    tolerance = (2 + RATE * rate * .1) / (duration * RATE)
    assert 0 <= frames[0][1]['tick'] - old_tick <= 4
    assert all(step>0 for step in offsets) and min_lag > GATE['slowmo_lag_s_gt']
    assert abs(measured-rate) <= tolerance and max(offsets) <= RATE*rate
    # Independently retrieve disk samples bracketing played values. The public
    # time series is interpolated linearly and must lie in the adjacent interval.
    for _,frame in frames[::max(1,len(frames)//5)]:
        traces = [await asyncio.to_thread(read,origin+f'/api/slowmo/0/{frame["tick"]+delta}') for delta in (0,1)]
        assert all(t['source']=='disk' for t in traces)
        for key in ('par','temperature_k','sea_level_m'):
            bounds = sorted(t['sample'][key] for t in traces)
            assert bounds[0]-1e-9 <= frame[key] <= bounds[1]+1e-9
    return {'pass':True, 'start_tick':old_tick, 'duration_seconds':duration, 'received':len(frames),
            'requested_rate':rate, 'measured_rate':measured, 'rate_tolerance':tolerance,
            'first':frames[0][1], 'last':frames[-1][1], 'max_frame_tick_increment':max(offsets),
            'minimum_lag_seconds_at_configured_tick_rate':min_lag, 'data_source':point['source']}


def globe_history(origin, start, db_file):
    ticks = [start, start + 16384]
    fingerprints = []
    records = []
    for tick in ticks:
        globe = read(origin+f'/api/globe/0/{tick}')
        sites = globe['sites']
        assert globe['tick']==tick and len(sites)==2562
        for cell in (0, 17, len(sites)-1):
            site = read(origin+f'/api/site/0/{tick}/{cell}')
            assert site==sites[cell]
        assert all(math.isfinite(s['temperature_k']) and math.isfinite(s['elevation_m']) for s in sites)
        assert min(s['elevation_m'] for s in sites) < max(s['elevation_m'] for s in sites)
        frame = read(origin+f'/api/timeline/0/{tick}')
        with sqlite3.connect(f'file:{db_file}?mode=ro', uri=True) as database:
            saved = database.execute('SELECT MAX(tick) FROM globe_frames WHERE world=0 AND tick<=?', (tick,)).fetchone()[0]
        assert saved is not None and frame['tick'] == saved
        exact = read(origin+f'/api/globe/0/{saved}')['sites']
        for field, key, scale in [('elevation_mm','elevation_m',1000), ('ice_mm','ice_m',1000),
                                  ('temperature_centikelvin','temperature_k',100),
                                  ('precipitation_umol_day','precipitation_umol_day',1)]:
            values=frame[field]
            assert len(values)==len(exact)
            assert all(abs(value-site[key]*scale)<=0.500001 for value,site in zip(values,exact))
        fingerprints.append(blake3(json.dumps(sites,sort_keys=True,allow_nan=False).encode()).hexdigest())
        records.append({'tick':tick,'cell_count':len(sites),'sample_17':sites[17],
                        'source':globe.get('source','historical-reconstruction'),'tier1_stored_tick':saved,
                        'tier1_payload_blake3':blake3(json.dumps(frame,sort_keys=True).encode()).hexdigest()})
    assert fingerprints[0]!=fingerprints[1] and records[0]['tier1_stored_tick']<records[1]['tier1_stored_tick']
    return {'pass':True,'frames':records,'frame_body_blake3':fingerprints}


async def subscribe(origin, world, channel, end):
    uri=f'{origin.replace("http://","ws://")}/ws?world={world}&channel={channel}&count=48'
    m={'frames':0,'nonempty':0,'samples':0,'uncompressed_ws_bytes':0,'changes':0}
    previous=-1
    prev_payload=None
    async with websockets.connect(uri,compression=None,open_timeout=10) as ws:
        while not end.is_set():
            try:frame=await asyncio.wait_for(ws.recv(),1.)
            except asyncio.TimeoutError:continue
            magic,version,ch,res,ident,tick,count=struct.unpack_from('<4sBBHIQI',frame)
            assert (magic,version,ch,res,ident)==(b'GNS2',1,channel,0,world)
            assert tick>previous and len(frame)==24+12*count
            assert all(abs(v)<float('inf') for _,v in struct.iter_unpack('<Id',frame[24:]))
            m['changes']+=prev_payload is not None and prev_payload!=frame[24:]
            previous=tick;prev_payload=frame[24:]
            m['frames']+=1;m['samples']+=count;m['nonempty']+=bool(count)
            m['uncompressed_ws_bytes']+=len(frame)+(2 if len(frame)<126 else (4 if len(frame)<65536 else 10))
    return m

async def soak(folder, qa):
    with daemon(folder,folder/'soak.sqlite','--bootstrap',qa/'canonical-200k.gnsz','--forks',2,'--ticks-per-second',512,qa_dir=qa) as (child,origin):
        baseline=read(origin+'/api/health')
        heads={r[0]:r[2] for r in baseline['worlds']}
        old_tick = heads[0] + 128
        first_observed_past_playback = None
        start=time.monotonic();rss=[];end=asyncio.Event()
        tasks={(id,ch):asyncio.create_task(subscribe(origin,id,ch,end)) for id in heads for ch in range(1,8)}
        try:
            catalog=await asyncio.to_thread(audit_catalog,origin)
            deadline=start
            while True:
                await asyncio.sleep(max(0,deadline-time.monotonic()))
                state=await asyncio.to_thread(read,origin+'/api/health')
                elapsed=time.monotonic()-start
                mem=next(int(l.split()[1])*1024 for l in Path(f'/proc/{child.pid}/status').read_text().splitlines() if l.startswith('VmRSS:'))
                rss.append([elapsed,mem])
                progress={row[0]:row[2]-heads[row[0]] for row in state['worlds']}
                if first_observed_past_playback is None and progress[0]>=512:
                    first_observed_past_playback = elapsed
                if elapsed>=GATE['wall_seconds_min'] and min(progress.values())>=GATE['live_ticks_min']:break
                if elapsed>1200:raise RuntimeError('soak made insufficient progress in 20 minutes')
                if any(task.done() for task in tasks.values()):
                    for task in tasks.values():
                        if task.done():task.result()
                    raise RuntimeError('subscriber disconnected')
                deadline+=GATE['rss_sample_seconds']
            replay = await disk_replay(origin, old_tick)
            assert replay['last']['tick'] <= heads[0]+512
            replay['minimum_observed_wall_lag_seconds'] = elapsed - first_observed_past_playback
            assert replay['minimum_observed_wall_lag_seconds'] > GATE['slowmo_lag_s_gt']
            globe = await asyncio.to_thread(globe_history, origin, old_tick, folder/'soak.sqlite')
            historical = await asyncio.to_thread(read,origin+f'/api/history/0/{old_tick}')
            assert historical['tick']==old_tick and len(historical['hash'])==64
            assert len(historical['ledger'])==8 and historical['life'] and historical['frame'] and historical['time_scales']
        finally:
            end.set()
            results=await asyncio.gather(*tasks.values(),return_exceptions=True)
        for r in results:
            if isinstance(r,BaseException):raise r
        stream_seconds = time.monotonic() - start
        streams = {f'{id}/{ch}':dict(result,bits_per_second=result['uncompressed_ws_bytes']*8/stream_seconds)
                   for (id,ch),result in zip(tasks,results)}
        window=[(t,n) for t,n in rss if t>=30]
        mt=statistics.mean(t for t,n in window);mn=statistics.mean(n for t,n in window)
        slope=sum((t-mt)*(n-mn) for t,n in window)/sum((t-mt)**2 for t,n in window)
        median=statistics.median(n for t,n in window)
        drift=slope*6000/mn
        band=max(abs(n/median-1) for t,n in window)
        checks = {
            'three_worlds_active':len(progress)==3 and all(r[3] is None for r in state['worlds']),
            'live_ticks':min(progress.values())>=GATE['live_ticks_min'],
            'wall_duration':elapsed>=GATE['wall_seconds_min'],
            'rss_slope':drift<=GATE['rss_drift_percent_per_min_max'],
            'rss_band':band<=GATE['rss_band_fraction_max'],
            'rss_total':max(n for t,n in rss)<=3_500_000_000,
            'orbital_bandwidth':all(streams[f'{i}/1']['bits_per_second']<=GATE['orbital_bps_max'] for i in heads),
            'macro_bandwidth':all(streams[f'{i}/2']['bits_per_second']<=GATE['macro_bps_max'] for i in heads),
            'subscribers':all(stream['frames']>0 for stream in streams.values()),
            'supported_measurements_received':all(streams[f'{i}/{ch}']['nonempty']>0 for i in heads for ch in (1,2,3,4,6,7)),
            'microscopy_measurements_received':all(streams[f'{i}/5']['nonempty']>0 for i in heads),
            'required_checkpoint_catalog':{e['name'] for e in catalog}>=set(GATE['checkpoint_names']),
            'disk_slowmo_replay':replay['pass'],'globe_history':globe['pass'],
            'process_survived':child.poll() is None,
        }
        return {'seconds':elapsed,'live_ticks':progress,'actual_rss_samples':rss,'peak_rss':max(n for t,n in rss),
                'rss_slope_percent_minute':drift,'max_rss_deviation_from_median':band,'measurement_checks':checks,
                'post_warmup_start_seconds':30,'streams':streams,'catalog':catalog,
                'disk_replay':replay, 'historical_tick':historical['tick'], 'globe_history':globe,
                'microscopy_host_tissue_stream':checks['microscopy_measurements_received'], 'microscopy_observable':'host organic micromoles', 'molecular_viral_microscopy':False, 'molecular_viral_fork':False,
                'unverified_in_this_soak':['molecular viral fork','drill-core fossil stratigraphy','ancestor resurrection assay'],
                'original_gate_certified':False}


def ancestor_trial(folder, qa):
    with daemon(folder, folder/'ancestor-lab.sqlite', '--ticks-per-second', 2048, qa_dir=qa) as (child,url):
        wait_head(child,url,2000)
        before = [read(url+f'/api/history/0/{t}')['hash'] for t in (0,2000)]
        query = url+'/api/lab/ancestry?world=0&ancestor_tick=0&present_tick=2000&steps='
        short = read(query+'1')
        assert short['end_counts']==[2,2] and short['relative_fitness_w'] is None and short['undefined_ratio_reason']
        long = read(query+'8000')
        assert long['source_world_hashes']==before
        ancestry=long['ancestry']
        if ancestry['relationship'] == 'pairwise MRCA':
            assert ancestry['present_replay_blake3']==before[1]
            assert len(ancestry['present_pair'])==2
            for field in ('first_child_id','present_id'):
                assert len({row[field] for row in ancestry['present_pair']})==2
        elif ancestry['relationship'] == 'observed ancestor of one selected present organism':
            assert ancestry['present_replay_blake3']==before[1]
        else:
            assert ancestry['relationship'] == 'historical genotype competition' and ancestry['reason']
        assert long['assay_ticks']==8000 and long['initial_counts']==[2,2] and long['atomic_drift']==[0]*8
        for i in (0,1):
            assert long['end_counts'][i]+long['cohort_deaths'][i]==2+long['descendant_births'][i]
        logs = [math.log(x/2) if x>0 else None for x in long['end_counts']]
        if logs[0] is None or logs[1] in (0,None):
            assert long['relative_fitness_w'] is None and long['undefined_ratio_reason']
        else:
            assert math.isclose(long['relative_fitness_w'],logs[0]/logs[1])
        assert before == [read(url+f'/api/history/0/{t}')['hash'] for t in (0,2000)]
        return {'short_undefined_ratio_pass':True,'competition':long,'pass':True,
                'pairwise_mrca_verified':ancestry['relationship']=='pairwise MRCA'}

def recovery(folder,qa,origin_file):
    dbp=folder/'recovery.sqlite';target=YEAR+65536
    with daemon(folder,dbp,'--bootstrap',origin_file,'--ticks-per-second',1024,qa_dir=qa) as (child,url):
        wait_head(child,url,YEAR+64)
        diagnostic=read(url+f'/api/history/0/{YEAR}')
        assert [YEAR,target] in diagnostic['pending']
        with sqlite3.connect(dbp) as db:
            row=db.execute('SELECT tick,digest FROM snapshots WHERE world=0 AND tick>=? AND tick<? ORDER BY tick DESC LIMIT 1',(YEAR,target)).fetchone()
        assert row
        child.kill();child.wait()
        assert child.returncode==-signal.SIGKILL
    with daemon(folder,dbp,'--ticks-per-second',0,qa_dir=qa) as (child,url):
        wait_head(child,url,target)
        recovered=read(url+f'/api/history/0/{target}')
    with daemon(folder,folder/'baseline.sqlite','--bootstrap',origin_file,'--ticks-per-second',0,qa_dir=qa) as (child,url):
        wait_head(child,url,target)
        reference=read(url+f'/api/history/0/{target}')
    assert reference['hash']==recovered['hash']
    with daemon(folder,folder/'quarantine.sqlite','--bootstrap',qa/'canonical-200k.gnsz','--forks',1,'--panic-custom-at',200400,'--ticks-per-second',1024,qa_dir=qa) as (child,url):
        wait_head(child,url,200800)
        state=read(url+'/api/health')['worlds']
        assert state[0][2]>=200800 and state[1][3] and state[1][2]<200400
        canonical=read(url+'/api/history/0/200768')['hash']
    with daemon(folder,folder/'untouched.sqlite','--bootstrap',qa/'canonical-200k.gnsz','--ticks-per-second',1024,qa_dir=qa) as (child,url):
        wait_head(child,url,200768)
        independent=read(url+'/api/history/0/200768')['hash']
    assert canonical==independent
    historical_forks = fork_trial(folder,qa)
    ancestor = ancestor_trial(folder,qa)
    return {'measurement_checks':{'l5_pending_sigkill_replay':True,'quarantine_isolation':True,'historical_http_forks':True,'private_ancestor_competition':ancestor['pass']},
            'ancestor_assay':ancestor,
            'historical_forks':historical_forks,'kill_signal':9,'persisted_pending_snapshot':row,'pending_jobs':diagnostic['pending'],
            'commit_tick':target,'reference':reference['hash'],'recovered':recovered['hash'],
            'quarantine':state,'unaffected_canonical':canonical}

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['soak','recovery']);p.add_argument('--out',type=Path,default=ROOT/'artifacts')
    args=p.parse_args();out=args.out.absolute()
    with tempfile.TemporaryDirectory(prefix='genesis-process-') as temp:
        folder=Path(temp)
        if args.mode=='soak':r=asyncio.run(soak(folder,out/'qa_checkpoints'))
        else:r=recovery(folder,out/'qa_checkpoints',out/'recovery-origin.gnsz')
        temp_output = out / (args.mode+'.json.tmp')
        temp_output.write_text(json.dumps(r,indent=2))
        temp_output.replace(out / (args.mode+'.json'))
        print(args.mode, 'evidence saved')
if __name__=='__main__':main()
