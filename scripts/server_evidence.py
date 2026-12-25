"""Cross-platform (Windows + Linux) Gate 3 live process-boundary diagnostics.
Verifies:
- 300s & >= 100,000-tick 3-world soak with flat RSS slope <= +0.5%/min & band <= 10%
- 21 GNS2 live WebSocket subscriptions + all 7 GNS3 structured WebSocket channels
- Bandwidth of those subscriptions and of full GNS3 orbital and macro frames, as the browser reads them
- Molecular viral fork #2 confocal antibody microscopy selectivity (matched vs mismatched probe)
- Drill-core stratigraphy + fossils + phylogeny + organism + imagination + causal + Field Probe + custom worlds
- Disk-backed 0.05x slow-mo replay lagging > 45s behind live head
- Mid-L5 hard kill (SIGKILL / TerminateProcess) deterministic hash recovery + custom-world quarantine isolation
- Private historical ancestor resurrection competition (/api/lab/ancestry)

A gate run reads and writes `artifacts/`. For a development world put `qa_checkpoints/` (with its
`index.json`) and `recovery-origin.gnsz` in another folder, and give that folder as --out and the
name of the starting checkpoint as --world. `soak --max-seconds N` ends early: the live_ticks check
then fails, but every other check still reports its number. A run from another world or with a time
limit is saved as `soak-dev.json` or `recovery-dev.json`, which no gate reads.
"""
import argparse
import asyncio
import collections
import contextlib
import json
import math
import os
import signal
import socket
import sqlite3
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import tomllib
import traceback
import urllib.error
import urllib.request
from pathlib import Path

import psutil
import websockets
import zstandard
from blake3 import blake3

ROOT = Path(__file__).resolve().parents[1]
EXE_SUFFIX = ".exe" if os.name == "nt" else ""
SERVER = ROOT / "target" / "release" / f"world-server{EXE_SUFFIX}"  # or --server
GATE_WORLD = "canonical-200k"
YEAR = 524288
RATE = 512
GATE = tomllib.loads((ROOT / "verification" / "gates.toml").read_text(encoding="utf-8"))["gate3"]
FULL_FRAMES = {1: 2562, 2: 512}  # GNS3 orbital: every cell; macro: the most organisms a frame can hold


# Time limits only decide when a stuck server is given up on; none of them is a pass criterion.
# A young world advances by hundreds of ticks/s and a mature one by a few, so each limit that waits
# for simulated ticks follows the measured tick rate, between its floor and CEILING_S. A server that
# stops advancing is given up on after STALL_S, whatever the rate was.
MARGIN = 4.0  # allowed slowdown against the measured rate
CEILING_S = 48 * 3600.0
REQUEST_FLOOR_S = 20.0
READY_FLOOR_S = 30.0
STOP_FLOOR_S = 15.0
WAIT_FLOOR_S = 180.0
SOAK_FLOOR_S = 1200.0
STALL_S = 300.0  # longest time without a new committed tick; world-server commits every few ticks
RATE_WINDOWS = 31  # measurements behind one rate, at least 5 s each
BATCH_TICKS = 64  # most ticks world-server commits at once
REPLAY_TICKS = 8192  # its snapshot interval: most ticks replayed behind one history read


class Pace:
    """Typical tick rate of the slowest running world, measured from the committed heads.

    The rate of a world is the median of its last windows: it follows a world that grows slower with
    age, while a single freeze, which fills one window, does not change it.
    """

    def __init__(self):
        self.before = None
        self.marks = {}
        self.windows = {}

    @property
    def rate(self):
        rates = [statistics.median(w) for w in self.windows.values()]
        return min(rates) if rates else self.before

    def restart(self):
        """A new server process: heads start over; the last rate holds until there is a new one."""
        self.before = self.rate
        self.marks = {}
        self.windows = {}

    def observe(self, worlds, window_s=5.0):
        now = time.monotonic()
        for world, _, head, quarantined in worlds:
            t0, h0 = self.marks.setdefault(world, (now, head))
            if quarantined or head <= h0 or now - t0 < window_s:
                continue
            rates = self.windows.setdefault(world, collections.deque(maxlen=RATE_WINDOWS))
            rates.append((head - h0) / (now - t0))
            self.marks[world] = (now, head)

    def measure(self, origin):
        """First measurement, for a request that comes before any wait."""
        end = time.monotonic() + WAIT_FLOOR_S
        while self.rate is None and time.monotonic() < end:
            self.observe(read(origin + "/api/health")["worlds"], window_s=1.0)
            time.sleep(0.1)

    def limit(self, ticks, floor_s):
        rate = self.rate
        if rate is None or ticks <= 0:
            return floor_s
        return min(max(floor_s, MARGIN * ticks / rate), CEILING_S)

    def report(self):
        return {
            "last_measured_ticks_per_second": self.rate,
            "slowdown_margin": MARGIN,
            "ceiling_seconds": CEILING_S,
            "stall_limit_seconds": STALL_S,
        }


class Stalls:
    """Time without a new committed tick per world, and the longest one of each server run.

    Seen at the polling interval, while a wait or the soak loop watches the heads.
    """

    def __init__(self):
        self.run = ""
        self.moved = {}
        self.longest = {}

    def restart(self, run):
        self.run = run
        self.moved = {}

    def observe(self, worlds):
        """Returns the running stall of every world, in seconds."""
        now = time.monotonic()
        stalls = {}
        for world, _, head, quarantined in worlds:
            t, last = self.moved.get(world, (now, head))
            stalls[world] = now - t
            if not quarantined:
                key = f"{self.run}/{world}"
                self.longest[key] = max(self.longest.get(key, 0.0), now - t)
            self.moved[world] = (now if head != last else t, head)
        return stalls

    def resume(self):
        """Observation was interrupted, so the time since the last one says nothing."""
        self.moved = {}


PACE = Pace()
STALLS = Stalls()


def read(url_or_req, ticks=0):
    """GET or POST; `ticks` is the most simulated ticks the server may have to run for the answer."""
    if ticks and PACE.rate is None:
        url = url_or_req if isinstance(url_or_req, str) else url_or_req.full_url
        PACE.measure(url.split("/api/")[0])
    limit = PACE.limit(ticks, WAIT_FLOOR_S) if ticks else REQUEST_FLOOR_S
    with urllib.request.urlopen(url_or_req, timeout=limit) as response:
        return json.load(response)


def post_json(url, payload, ticks=0):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    return read(req, ticks)


def port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def process_rss_bytes(pid: int) -> int:
    return int(psutil.Process(pid).memory_info().rss)


@contextlib.contextmanager
def daemon(folder: Path, db: Path, *args, qa_dir: Path):
    p = port()
    PACE.restart()
    STALLS.restart(db.stem)
    kwargs = {}
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    with open(folder / "server.log", "ab") as log:
        child = subprocess.Popen(
            [str(SERVER), "--db", str(db), "--bind", f"127.0.0.1:{p}", "--checkpoints", str(qa_dir), *map(str, args)],
            cwd=ROOT,
            stdout=log,
            stderr=log,
            **kwargs,
        )
        origin = f"http://127.0.0.1:{p}"
        try:
            # A restart replays the ticks since the last snapshot before it listens.
            ready = time.monotonic() + PACE.limit(REPLAY_TICKS, READY_FLOOR_S)
            while time.monotonic() < ready:
                if child.poll() is not None:
                    txt = (folder / "server.log").read_text(encoding="utf-8", errors="ignore")
                    raise RuntimeError(f"server exited {child.returncode}: {txt[-1800:]}")
                try:
                    read(origin + "/api/health")
                    break
                except OSError:
                    time.sleep(0.05)
            else:
                raise RuntimeError("server failed readiness check")
            yield child, origin
        finally:
            if child.poll() is None:
                if os.name == "nt":
                    child.terminate()
                    try:
                        child.wait(timeout=PACE.limit(BATCH_TICKS, STOP_FLOOR_S))
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()
                else:
                    child.send_signal(signal.SIGINT)
                    try:
                        child.wait(timeout=PACE.limit(BATCH_TICKS, STOP_FLOOR_S))
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()
                        raise RuntimeError("server failed to stop after SIGINT")


def wait_head(child, url, target, world=0):
    start = time.monotonic()
    first = None
    STALLS.resume()
    while True:
        worlds = read(url + "/api/health")["worlds"]
        head = next(r[2] for r in worlds if r[0] == world)
        elapsed = time.monotonic() - start
        first = head if first is None else first
        stalled = STALLS.observe(worlds)[world]
        PACE.observe(worlds, window_s=0.5 if head >= target else 5.0)
        if head >= target:
            return head
        if child.poll() is not None:
            raise RuntimeError("premature server termination")
        if elapsed > PACE.limit(target - first, WAIT_FLOOR_S) or stalled > STALL_S:
            raise RuntimeError(
                f"world {world} reached tick {head} of {target} in {elapsed:.0f} s, "
                f"last progress {stalled:.0f} s ago, rate {PACE.rate} ticks/s"
            )
        time.sleep(0.025)


def audit_catalog(origin):
    result = []
    names = set()
    for entry in read(origin + "/api/qa/checkpoints"):
        name = entry["name"]
        assert name not in names
        names.add(name)
        with urllib.request.urlopen(origin + "/api/qa/checkpoints/" + name, timeout=20) as response:
            data = response.read()
            assert response.headers.get_content_type() == "application/octet-stream"
        magic, version, size = struct.unpack_from("<4sIQ", data)
        assert magic == b"GNSC" and version >= 1 and 0 < size <= 256 * 1024 ** 2
        raw = zstandard.ZstdDecompressor().decompress(data[48:], max_output_size=size, allow_extra_data=False)
        state = blake3(raw).hexdigest()
        file_hash = blake3(data).hexdigest()
        assert len(raw) == size and state == data[16:48].hex() == entry["state_blake3"]
        assert file_hash == entry["file_blake3"]
        result.append(
            {
                "name": name,
                "tick": entry["tick"],
                "bytes": len(data),
                "state_blake3": state,
                "file_blake3": file_hash,
            }
        )
    assert result
    return result


def confocal_selectivity(origin, world_id):
    """Images one infected host with the antibody of its strongest strain and with a mismatched one.

    An antibody binds the complement of an epitope (`memory_affinity` in sim-patho), so the matched
    probe is the inverted epitope and the epitope itself is the worst possible match.
    """

    def image(probe_a, probe_b, host=None):
        body = {"world": world_id, "host_id": host, "probe_a": str(probe_a), "probe_b": str(probe_b)}
        return post_json(origin + "/api/microscopy/confocal", body)

    def strains(micro):
        loads = collections.Counter()
        for voxel in micro["packet"]["voxels"]:
            for _strain, epitope, load in voxel["loads"]:
                loads[epitope] += load
        return loads

    # The world runs on between the two images: a host can die or clear the strain meanwhile.
    for _ in range(5):
        first = image(0, 0)  # without a host id the server takes an infected host, if there is one
        seen = strains(first)
        assert seen, "no host of this world is infected"
        epitope = max(seen, key=seen.get)
        micro = image(epitope ^ 0xFFFFFFFFFFFFFFFF, epitope, first["host_id"])
        load = strains(micro)[epitope]
        if micro["host_id"] == first["host_id"] and load > 0:
            break
    else:
        raise AssertionError("no infection lasted from one image to the next")
    patho = read(f"{origin}/api/lab/causal?world={world_id}")["patho"]
    return {
        "active_strains": patho["active_strains"],
        "infected_hosts": patho["infected_hosts"],
        "particle_umol": patho["particle_umol"],
        "tick": micro["tick"],
        "host_id": micro["host_id"],
        "epitope": f"{epitope:016x}",
        "load_umol": load,
        "voxels": micro["voxel_count"],
        "matched_fluorescence": micro["fluorescence_a"],
        "mismatched_fluorescence": micro["fluorescence_b"],
    }


def verify_phase_b_endpoints(origin, world_id, tick):
    # 1. Drill-core stratigraphy + fossils
    drill = read(f"{origin}/api/drill/{world_id}/{tick}/42", REPLAY_TICKS)
    assert drill["cell"] == 42 and drill["layer_count"] >= 0 and isinstance(drill["layers"], list)

    # 2. Phylogeny tree from SQLite
    phylo = read(f"{origin}/api/phylogeny/{world_id}?limit=64")
    assert phylo["live_population"] > 0 and len(phylo["rows"]) > 0

    # 3. Organism detail + sandboxed imagination rollout
    org_id = phylo["rows"][0]["id"]
    causal = read(f"{origin}/api/lab/causal?world={world_id}")
    assert causal["ocean_omega"] > 0.0 and causal["temperature_k"] > 200.0
    imag = post_json(
        origin + "/api/lab/imagination",
        {"world": world_id, "action_plan": [[0.5, 0.1, 0.0, 0.0], [-0.4, 0.2, 0.0, 0.0]]},
    )
    assert imag["sandboxed"] is True and len(imag["predicted_s_hat"]) >= 1

    # 4. Pure-physics Field Probe perturbation (rate-limited, atomic conservation audited server-side)
    probe_res = post_json(
        origin + "/api/probe",
        {"world": 2, "cell": 10, "kind": "acoustic-pulse", "magnitude": 1.0},
        BATCH_TICKS,
    )
    assert probe_res["applied"] is True

    return {
        "drill_core_layers": drill["layer_count"],
        "phylogeny_rows": len(phylo["rows"]),
        "imagination_horizon": imag["horizon"],
        "field_probe_applied": True,
        "sample_organism_id": org_id,
    }


async def verify_gns3_channels(origin, world_id=2):
    out = {}
    for ch in range(1, 8):
        uri = f"{origin.replace('http://', 'ws://')}/ws?world={world_id}&channel={ch}&format=gns3&count=16"
        async with websockets.connect(uri, compression=None, open_timeout=10) as ws:
            raw = await asyncio.wait_for(ws.recv(), 5.0)
            magic, ver, rch, _flags, wid, tick, payload_len = struct.unpack_from("<4sBBHIQI", raw)
            # Macro packets are version 3 since their flora entries name an organism.
            assert magic == b"GNS3" and ver == (3 if ch == 2 else 2) and rch == ch and wid == world_id
            assert len(raw) == 24 + payload_len
            out[str(ch)] = {"bytes": len(raw), "tick": tick}
    return out


def first_tick(qa: Path, world: str) -> int:
    """Tick of a checkpoint, from the manifest beside it."""
    index = json.loads((qa / "index.json").read_text(encoding="utf-8"))
    tick = next(e["tick"] for e in index if e["name"] == world)
    assert world != GATE_WORLD or tick == 200_000, f"{GATE_WORLD} is at tick {tick}"
    return tick


def fork_and_custom_world_trial(folder: Path, qa: Path, world: str):
    origin = first_tick(qa, world)
    start = origin + 113
    target = start + 1200
    bootstrap = qa / f"{world}.gnsz"
    with daemon(folder, folder / "post-forks.sqlite", "--bootstrap", bootstrap, "--ticks-per-second", 1024, qa_dir=qa) as (child, url):
        wait_head(child, url, start + 128)

        def post_fork(name, scenario="identical"):
            body = {"name": name, "scenario": scenario, "world": 0, "tick": start}
            return post_json(url + "/api/forks", body, REPLAY_TICKS)["world"]

        twins = [post_fork("replay-a"), post_fork("replay-b")]
        impacted = post_fork("impact-http", "impact")
        assert sorted(twins + [impacted]) == [1, 2, 3]
        try:
            post_fork("one-too-many")
        except urllib.error.HTTPError as exc:
            refusal = exc.read().decode("utf-8", errors="ignore")
            assert exc.code == 400 and "limit" in refusal.lower()
        else:
            raise AssertionError("server accepted more than three custom worlds")
        for i in twins + [impacted]:
            wait_head(child, url, target, i)
        origins = [read(f"{url}/api/history/{i}/{start}", REPLAY_TICKS)["hash"] for i in [0, *twins]]
        histories = [read(f"{url}/api/history/{i}/{target}", REPLAY_TICKS) for i in [0, *twins, impacted]]
        hashes = [r["hash"] for r in histories]
        assert len(set(origins)) == 1 and len(set(hashes[:3])) == 1 and hashes[3] != hashes[0]
        assert all(r["tick"] == target for r in histories)
        assert len(read(url + "/api/health")["worlds"]) == 4
        assert len({tuple(r["ledger"]) for r in histories}) == 1

    # Also test POST /api/worlds custom laws validation + creation (including star spectrum, viscosity, vents, radiation)
    with daemon(folder, folder / "custom-world.sqlite", "--bootstrap", bootstrap, "--ticks-per-second", 1024, qa_dir=qa) as (child, url):
        wait_head(child, url, origin + 128)
        cw = post_json(
            url + "/api/worlds",
            {
                "name": "custom-red-dwarf",
                "seed": 99999,
                "physics": {
                    "t_star_k": 3800.0,
                    "water_viscosity_pas": 0.002,
                    "vent_flux_scale": 1.5,
                    "radiation_scale": 1.25,
                },
            },
            BATCH_TICKS,
        )
        assert cw["world"] == 1
        wait_head(child, url, 256, 1)
        # Invalid custom star temperature must be rejected with 400
        try:
            post_json(
                url + "/api/worlds",
                {"name": "bad-star", "seed": 78, "physics": {"t_star_k": 100.0}},
                BATCH_TICKS,
            )
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        else:
            raise AssertionError("server accepted invalid custom physics")
        # The world's own TimeScales with only nutrient_accel = 2 must be refused by the server's check.
        clocks = read(f"{url}/api/history/0/{origin + 128}", REPLAY_TICKS)["time_scales"]
        assert clocks["nutrient_accel"] == 1
        try:
            post_json(
                url + "/api/worlds",
                {"name": "bad-clocks", "seed": 77, "clocks": {**clocks, "nutrient_accel": 2}},
                BATCH_TICKS,
            )
        except urllib.error.HTTPError as exc:
            assert exc.code == 400 and "acceleration law" in exc.read().decode("utf-8", errors="ignore")
        else:
            raise AssertionError("server accepted invalid custom TimeScales")

    with daemon(folder, folder / "post-reference.sqlite", "--bootstrap", bootstrap, "--ticks-per-second", 0, qa_dir=qa) as (child, url):
        wait_head(child, url, target)
        independent = read(f"{url}/api/history/0/{target}", REPLAY_TICKS)["hash"]
    assert independent == hashes[0]
    return {
        "fork_tick": start,
        "checked_tick": target,
        "fork_ids": twins + [impacted],
        "origin_hashes": origins,
        "state_hashes": hashes,
        "canonical_no_forks_hash": independent,
        "cap_refusal": refusal,
        "identical_replay_pass": True,
        "isolated_intervention_pass": True,
        "custom_world_api_pass": True,
    }


async def disk_replay(origin, old_tick):
    rate = GATE["slowmo_rate"]
    point = await asyncio.to_thread(read, origin + f"/api/slowmo/0/{old_tick}")
    assert point["source"] == "disk" and point["sample"]["tick"] == old_tick
    uri = f"{origin.replace('http://', 'ws://')}/ws/replay?world=0&from={old_tick}&rate={rate}"
    frames = []
    async with websockets.connect(uri, compression=None, open_timeout=10) as ws:
        while len(frames) < 2 or frames[-1][0] - frames[0][0] < 6:
            now = json.loads(await asyncio.wait_for(ws.recv(), 5))
            arrived = time.monotonic()
            assert now["rate"] == rate and now["tick"] >= old_tick
            assert all(math.isfinite(now[k]) for k in ("par", "temperature_k", "sea_level_m"))
            assert isinstance(now.get("poses"), list)
            frames.append((arrived, now))
    duration = frames[-1][0] - frames[0][0]
    offsets = [(b[1]["tick"] - a[1]["tick"]) for a, b in zip(frames, frames[1:])]
    measured = (frames[-1][1]["tick"] - frames[0][1]["tick"]) / (duration * RATE)
    min_lag = min((row["live_tick"] - row["tick"]) / RATE for _, row in frames)
    tolerance = (4 + RATE * rate * 0.20) / (duration * RATE)
    assert 0 <= frames[0][1]["tick"] - old_tick <= 6
    assert all(step > 0 for step in offsets) and min_lag > GATE["slowmo_lag_s_gt"]
    assert abs(measured - rate) <= tolerance and max(offsets) <= RATE * rate * 1.5
    for _, frame in frames[:: max(1, len(frames) // 5)]:
        traces = [await asyncio.to_thread(read, origin + f"/api/slowmo/0/{frame['tick'] + delta}") for delta in (0, 1)]
        assert all(t["source"] == "disk" for t in traces)
        for key in ("par", "temperature_k", "sea_level_m"):
            bounds = sorted(t["sample"][key] for t in traces)
            assert bounds[0] - 1e-9 <= frame[key] <= bounds[1] + 1e-9
    return {
        "pass": True,
        "start_tick": old_tick,
        "duration_seconds": duration,
        "received": len(frames),
        "requested_rate": rate,
        "measured_rate": measured,
        "rate_tolerance": tolerance,
        "first": frames[0][1],
        "last": frames[-1][1],
        "max_frame_tick_increment": max(offsets),
        "minimum_lag_seconds_at_configured_tick_rate": min_lag,
        "data_source": point["source"],
    }


def globe_history(origin, start, db_file):
    ticks = [start, start + 16384]
    fingerprints = []
    records = []
    for tick in ticks:
        globe = read(origin + f"/api/globe/0/{tick}", REPLAY_TICKS)
        sites = globe["sites"]
        assert globe["tick"] == tick and len(sites) == 2562
        for cell in (0, 17, len(sites) - 1):
            site = read(origin + f"/api/site/0/{tick}/{cell}", REPLAY_TICKS)
            assert site == sites[cell]
        assert all(math.isfinite(s["temperature_k"]) and math.isfinite(s["elevation_m"]) for s in sites)
        assert min(s["elevation_m"] for s in sites) < max(s["elevation_m"] for s in sites)
        frame = read(origin + f"/api/timeline/0/{tick}")
        with sqlite3.connect(f"file:{db_file.as_posix()}?mode=ro", uri=True) as database:
            saved = database.execute("SELECT MAX(tick) FROM globe_frames WHERE world=0 AND tick<=?", (tick,)).fetchone()[0]
        assert saved is not None and frame["tick"] == saved
        exact = read(origin + f"/api/globe/0/{saved}", REPLAY_TICKS)["sites"]
        for field, key, scale in [
            ("elevation_mm", "elevation_m", 1000),
            ("ice_mm", "ice_m", 1000),
            ("temperature_centikelvin", "temperature_k", 100),
            ("precipitation_umol_day", "precipitation_umol_day", 1),
        ]:
            values = frame[field]
            assert len(values) == len(exact)
            assert all(abs(value - site[key] * scale) <= 0.500001 for value, site in zip(values, exact))
        fingerprints.append(blake3(json.dumps(sites, sort_keys=True, allow_nan=False).encode()).hexdigest())
        records.append(
            {
                "tick": tick,
                "cell_count": len(sites),
                "sample_17": sites[17],
                "tier1_stored_tick": saved,
                "tier1_payload_blake3": blake3(json.dumps(frame, sort_keys=True).encode()).hexdigest(),
            }
        )
    assert fingerprints[0] != fingerprints[1] and records[0]["tier1_stored_tick"] < records[1]["tier1_stored_tick"]
    return {"pass": True, "frames": records, "frame_body_blake3": fingerprints}


async def subscribe(origin, world, channel, end):
    uri = f"{origin.replace('http://', 'ws://')}/ws?world={world}&channel={channel}&count=48"
    m = {"frames": 0, "nonempty": 0, "samples": 0, "uncompressed_ws_bytes": 0, "changes": 0}
    previous = -1
    prev_payload = None
    async with websockets.connect(uri, compression=None, open_timeout=10) as ws:
        while not end.is_set():
            try:
                frame = await asyncio.wait_for(ws.recv(), 1.0)
            except asyncio.TimeoutError:
                continue
            magic, version, ch, res, ident, tick, count = struct.unpack_from("<4sBBHIQI", frame)
            assert (magic, version, ch, res, ident) == (b"GNS2", 1, channel, 0, world)
            assert tick > previous and len(frame) == 24 + 12 * count
            assert all(abs(v) < float("inf") for _, v in struct.iter_unpack("<Id", frame[24:]))
            m["changes"] += prev_payload is not None and prev_payload != frame[24:]
            previous = tick
            prev_payload = frame[24:]
            m["frames"] += 1
            m["samples"] += count
            m["nonempty"] += bool(count)
            m["uncompressed_ws_bytes"] += len(frame) + (2 if len(frame) < 126 else (4 if len(frame) < 65536 else 10))
    return m


async def subscribe_structured(origin, world, channel, count, end):
    """Reads whole GNS3 frames, by far the largest a client can ask for, and counts their bytes."""
    uri = f"{origin.replace('http://', 'ws://')}/ws?world={world}&channel={channel}&format=gns3&count={count}"
    m = {"frames": 0, "largest_frame_bytes": 0, "uncompressed_ws_bytes": 0}
    async with websockets.connect(uri, compression=None, open_timeout=10, max_size=None) as ws:
        while not end.is_set():
            try:
                frame = await asyncio.wait_for(ws.recv(), 1.0)
            except asyncio.TimeoutError:
                continue
            magic, _version, ch, _flags, wid, _tick, size = struct.unpack_from("<4sBBHIQI", frame)
            assert (magic, ch, wid, size) == (b"GNS3", channel, world, len(frame) - 24)
            m["frames"] += 1
            m["largest_frame_bytes"] = max(m["largest_frame_bytes"], len(frame))
            m["uncompressed_ws_bytes"] += len(frame) + (2 if len(frame) < 126 else (4 if len(frame) < 65536 else 10))
    return m


async def attempt(errors, name, work):
    """Runs a closing check. A failed one is recorded and counts as failed; the rest still report."""
    try:
        return await work
    except Exception as exc:
        errors[name] = f"{type(exc).__name__}: {exc}" if str(exc) else traceback.format_exc(limit=-2)
        return {}


async def soak(folder: Path, qa: Path, world: str, max_seconds=None):
    with daemon(
        folder,
        folder / "soak.sqlite",
        "--bootstrap",
        qa / f"{world}.gnsz",
        "--forks",
        2,
        "--ticks-per-second",
        512,
        qa_dir=qa,
    ) as (child, origin):
        baseline = read(origin + "/api/health")
        heads = {r[0]: r[2] for r in baseline["worlds"]}
        old_tick = heads[0] + 128
        first_observed_past_playback = None
        start = time.monotonic()
        rss = []
        STALLS.observe(baseline["worlds"])
        end = asyncio.Event()
        tasks = {f"{wid}/{ch}": asyncio.create_task(subscribe(origin, wid, ch, end)) for wid in heads for ch in range(1, 8)}
        tasks |= {
            f"{wid}/{ch}/gns3": asyncio.create_task(subscribe_structured(origin, wid, ch, count, end))
            for wid in heads
            for ch, count in FULL_FRAMES.items()
        }
        errors = {}
        try:
            catalog = await attempt(errors, "catalog", asyncio.to_thread(audit_catalog, origin)) or []
            gns3_summary = await attempt(errors, "gns3_channels", verify_gns3_channels(origin, world_id=2))
            first_image = await attempt(
                errors, "viral_microscopy_at_start", asyncio.to_thread(confocal_selectivity, origin, 2)
            )
            deadline = start
            while True:
                await asyncio.sleep(max(0, deadline - time.monotonic()))
                state = await asyncio.to_thread(read, origin + "/api/health")
                stalled = max(STALLS.observe(state["worlds"]).values())
                elapsed = time.monotonic() - start
                mem = process_rss_bytes(child.pid)
                rss.append([elapsed, mem])
                progress = {row[0]: row[2] - heads[row[0]] for row in state["worlds"]}
                if first_observed_past_playback is None and progress[0] >= 512:
                    first_observed_past_playback = elapsed
                if elapsed >= GATE["wall_seconds_min"] and min(progress.values()) >= GATE["live_ticks_min"]:
                    break
                if max_seconds is not None and elapsed >= max_seconds:
                    break
                PACE.observe(state["worlds"])
                allowed = max(PACE.limit(GATE["live_ticks_min"], SOAK_FLOOR_S), GATE["wall_seconds_min"])
                if elapsed > allowed or stalled > STALL_S:
                    raise RuntimeError(
                        f"soak made insufficient progress: {progress} ticks in {elapsed:.0f} s of {allowed:.0f} s allowed, "
                        f"last progress of the slowest world {stalled:.0f} s ago, rate {PACE.rate} ticks/s"
                    )
                if any(task.done() for task in tasks.values()):
                    for task in tasks.values():
                        if task.done():
                            task.result()
                    raise RuntimeError("subscriber disconnected")
                deadline += GATE["rss_sample_seconds"]

            async def slow_replay():
                replay = await disk_replay(origin, old_tick)
                assert replay["last"]["tick"] <= heads[0] + 1024
                assert first_observed_past_playback is not None, "the live world never left the replayed ticks behind"
                replay["minimum_observed_wall_lag_seconds"] = elapsed - first_observed_past_playback
                assert replay["minimum_observed_wall_lag_seconds"] > GATE["slowmo_lag_s_gt"]
                return replay

            def full_history():
                historical = read(origin + f"/api/history/0/{old_tick}", REPLAY_TICKS)
                assert historical["tick"] == old_tick and len(historical["hash"]) == 64
                assert len(historical["ledger"]) == 8 and historical["life"] and historical["frame"] and historical["time_scales"]
                return historical

            replay = await attempt(errors, "disk_slowmo_replay", slow_replay())
            globe = await attempt(
                errors, "globe_history", asyncio.to_thread(globe_history, origin, old_tick, folder / "soak.sqlite")
            )
            historical = await attempt(errors, "full_history", asyncio.to_thread(full_history))
            phase_b = await attempt(
                errors, "phase_b_endpoints", asyncio.to_thread(verify_phase_b_endpoints, origin, 0, old_tick)
            )
            viral = await attempt(errors, "viral_microscopy", asyncio.to_thread(confocal_selectivity, origin, 2))
        finally:
            end.set()
            results = await asyncio.gather(*tasks.values(), return_exceptions=True)
        for r in results:
            if isinstance(r, BaseException):
                raise r
        stream_seconds = time.monotonic() - start
        streams = {
            name: dict(result, bits_per_second=result["uncompressed_ws_bytes"] * 8 / stream_seconds)
            for name, result in zip(tasks, results)
        }

        def within(channel, limit):
            return all(streams[f"{i}/{channel}{f}"]["bits_per_second"] <= limit for i in heads for f in ("", "/gns3"))

        window = [(t, n) for t, n in rss if t >= 30]
        assert len(window) >= 3, "too short for a memory slope"
        mt = statistics.mean(t for t, n in window)
        mn = statistics.mean(n for t, n in window)
        slope = sum((t - mt) * (n - mn) for t, n in window) / sum((t - mt) ** 2 for t, n in window)
        median = statistics.median(n for t, n in window)
        drift = slope * 6000 / mn
        band = max(abs(n / median - 1) for t, n in window)
        checks = {
            "three_worlds_active": len(progress) == 3 and all(r[3] is None for r in state["worlds"]),
            "live_ticks": min(progress.values()) >= GATE["live_ticks_min"],
            "wall_duration": elapsed >= GATE["wall_seconds_min"],
            "rss_slope": drift <= GATE["rss_drift_percent_per_min_max"],
            "rss_band": band <= GATE["rss_band_fraction_max"],
            "rss_total": max(n for _, n in rss) <= 3_500_000_000,
            "orbital_bandwidth": within(1, GATE["orbital_bps_max"]),
            "macro_bandwidth": within(2, GATE["macro_bps_max"]),
            "subscribers": all(stream["frames"] > 0 for stream in streams.values()),
            "supported_measurements_received": all(streams[f"{i}/{ch}"]["nonempty"] > 0 for i in heads for ch in (1, 2, 3, 4, 6, 7)),
            "microscopy_measurements_received": all(streams[f"{i}/5"]["nonempty"] > 0 for i in heads),
            "gns3_all_seven_channels_live": len(gns3_summary) == 7,
            "molecular_viral_fork_and_confocal_microscopy": viral.get("active_strains", 0) > 0
            and viral.get("matched_fluorescence", 0) > viral.get("mismatched_fluorescence", 0),
            "drill_core_phylogeny_and_phase_b_apis": phase_b.get("phylogeny_rows", 0) > 0
            and phase_b.get("field_probe_applied", False),
            "required_checkpoint_catalog": {e["name"] for e in catalog} >= set(GATE["checkpoint_names"]),
            "disk_slowmo_replay": replay.get("pass", False),
            "globe_history": globe.get("pass", False) and bool(historical),
            "process_survived": child.poll() is None,
        }
        rates = {wid: ticks / elapsed for wid, ticks in progress.items()}
        return {
            "world": world,
            "first_tick": heads[0],
            "max_seconds": max_seconds,
            "ticks_per_second": rates,
            "estimated_seconds_for_live_ticks_min": GATE["live_ticks_min"] / max(min(rates.values()), 1e-9),
            "check_errors": errors,
            "seconds": elapsed,
            "live_ticks": progress,
            "time_limits": PACE.report(),
            "longest_stall_seconds": STALLS.longest,
            "actual_rss_samples": rss,
            "peak_rss": max(n for _, n in rss),
            "rss_slope_percent_minute": drift,
            "max_rss_deviation_from_median": band,
            "measurement_checks": checks,
            "post_warmup_start_seconds": 30,
            "streams": streams,
            "gns3_channels": gns3_summary,
            "phase_b_endpoints": phase_b,
            "catalog": catalog,
            "disk_replay": replay,
            "historical_tick": historical.get("tick"),
            "globe_history": globe,
            "molecular_viral_microscopy": checks["molecular_viral_fork_and_confocal_microscopy"],
            "molecular_viral_fork": viral.get("active_strains", 0) > 0,
            "viral_microscopy": viral,
            "viral_microscopy_at_start": first_image,
            "original_gate_certified": all(checks.values()),
        }


def ancestor_trial(folder: Path, qa: Path):
    with daemon(folder, folder / "ancestor-lab.sqlite", "--ticks-per-second", 2048, qa_dir=qa) as (child, url):
        wait_head(child, url, 2000)
        before = [read(url + f"/api/history/0/{t}", REPLAY_TICKS)["hash"] for t in (0, 2000)]
        query = url + "/api/lab/ancestry?world=0&ancestor_tick=0&present_tick=2000&steps="
        short = read(query + "1", 2 * REPLAY_TICKS)
        assert short["end_counts"] == [2, 2] and short["relative_fitness_w"] is None and short["undefined_ratio_reason"]
        long_res = read(query + "6000", 2 * REPLAY_TICKS + 6000)
        assert long_res["source_world_hashes"] == before
        anc = long_res["ancestry"]
        assert anc["relationship"] in (
            "pairwise MRCA",
            "observed ancestor of one selected present organism",
            "historical genotype competition",
        )
        assert long_res["assay_ticks"] == 6000 and long_res["initial_counts"] == [2, 2] and long_res["atomic_drift"] == [0] * 8
        for i in (0, 1):
            assert long_res["end_counts"][i] + long_res["cohort_deaths"][i] == 2 + long_res["descendant_births"][i]
        assert before == [read(url + f"/api/history/0/{t}", REPLAY_TICKS)["hash"] for t in (0, 2000)]
        return {
            "short_undefined_ratio_pass": True,
            "competition": long_res,
            "pass": True,
            "pairwise_mrca_verified": anc["relationship"] == "pairwise MRCA",
        }


def recovery(folder: Path, qa: Path, origin_file: Path, world: str):
    dbp = folder / "recovery.sqlite"
    target = YEAR + 65536
    with daemon(folder, dbp, "--bootstrap", origin_file, "--ticks-per-second", 1024, qa_dir=qa) as (child, url):
        wait_head(child, url, YEAR + 64)
        diagnostic = read(url + f"/api/history/0/{YEAR}", REPLAY_TICKS)
        assert [YEAR, target] in diagnostic["pending"]
        with sqlite3.connect(dbp) as db:
            row = db.execute(
                "SELECT tick,digest FROM snapshots WHERE world=0 AND tick>=? AND tick<? ORDER BY tick DESC LIMIT 1",
                (YEAR, target),
            ).fetchone()
        assert row
        child.kill()
        child.wait()
        assert child.returncode != 0
    # The job must still have been pending when the process died. Reading only, so that the restarted
    # server finds the write-ahead log exactly as the kill left it.
    with contextlib.closing(sqlite3.connect(f"file:{dbp.as_posix()}?mode=ro", uri=True)) as db:
        kill_tick = db.execute("SELECT head FROM worlds WHERE id=0").fetchone()[0]
    assert YEAR <= kill_tick < target, f"killed at tick {kill_tick}, outside [{YEAR}, {target})"
    with daemon(folder, dbp, "--ticks-per-second", 0, qa_dir=qa) as (child, url):
        wait_head(child, url, target)
        recovered = read(url + f"/api/history/0/{target}", REPLAY_TICKS)
    with daemon(folder, folder / "baseline.sqlite", "--bootstrap", origin_file, "--ticks-per-second", 0, qa_dir=qa) as (child, url):
        wait_head(child, url, target)
        reference = read(url + f"/api/history/0/{target}", REPLAY_TICKS)
    assert reference["hash"] == recovered["hash"]
    first = first_tick(qa, world)
    with daemon(
        folder,
        folder / "quarantine.sqlite",
        "--bootstrap",
        qa / f"{world}.gnsz",
        "--forks",
        1,
        "--panic-custom-at",
        first + 400,
        "--ticks-per-second",
        1024,
        qa_dir=qa,
    ) as (child, url):
        wait_head(child, url, first + 800)
        state = read(url + "/api/health")["worlds"]
        assert state[0][2] >= first + 800 and state[1][3] and state[1][2] < first + 400
        canonical = read(f"{url}/api/history/0/{first + 768}", REPLAY_TICKS)["hash"]
    with daemon(folder, folder / "untouched.sqlite", "--bootstrap", qa / f"{world}.gnsz", "--ticks-per-second", 1024, qa_dir=qa) as (child, url):
        wait_head(child, url, first + 768)
        independent = read(f"{url}/api/history/0/{first + 768}", REPLAY_TICKS)["hash"]
    assert canonical == independent
    historical_forks = fork_and_custom_world_trial(folder, qa, world)
    ancestor = ancestor_trial(folder, qa)
    return {
        "world": world,
        "first_tick": first,
        "measurement_checks": {
            "l5_pending_hard_kill_replay": True,
            "quarantine_isolation": True,
            "historical_http_forks_and_custom_worlds": True,
            "private_ancestor_competition": ancestor["pass"],
        },
        "time_limits": PACE.report(),
        "longest_stall_seconds": STALLS.longest,
        "ancestor_assay": ancestor,
        "historical_forks": historical_forks,
        "persisted_pending_snapshot": list(row),
        "pending_jobs": diagnostic["pending"],
        "kill_tick": kill_tick,
        "commit_tick": target,
        "reference": reference["hash"],
        "recovered": recovered["hash"],
        "quarantine": state,
        "unaffected_canonical": canonical,
    }


def main():
    global SERVER
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["soak", "recovery"])
    p.add_argument("--out", type=Path, default=ROOT / "artifacts")
    p.add_argument("--server", type=Path, default=SERVER, help="world-server binary")
    p.add_argument("--world", default=GATE_WORLD, help="checkpoint in <out>/qa_checkpoints to start from")
    p.add_argument("--max-seconds", type=float, help="soak only: end early, for a development run")
    args = p.parse_args()
    out = args.out.absolute()
    SERVER = args.server.absolute()
    if args.max_seconds is not None and args.mode != "soak":
        p.error("--max-seconds only applies to soak")
    with tempfile.TemporaryDirectory(prefix="genesis-process-") as temp:
        folder = Path(temp)
        if args.mode == "soak":
            r = asyncio.run(soak(folder, out / "qa_checkpoints", args.world, args.max_seconds))
        else:
            r = recovery(folder, out / "qa_checkpoints", out / "recovery-origin.gnsz", args.world)
        gate_run = args.world == GATE_WORLD and args.max_seconds is None
        name = args.mode if gate_run else args.mode + "-dev"
        temp_output = out / (name + ".json.tmp")
        temp_output.write_text(json.dumps(r, indent=2) + "\n", encoding="utf-8")
        temp_output.replace(out / (name + ".json"))
        print(name, "evidence saved")


if __name__ == "__main__":
    main()
