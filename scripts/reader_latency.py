"""Reader latency and tick rate of one world-server on a given checkpoint.

Six readers run at once: /api/health and /api/organism requests, new macro and orbital GNS3 sockets
up to their first frame, and two sockets that stay open and record the time between frames.
"""
import argparse
import asyncio
import json
import math
import os
import signal
import socket
import struct
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import psutil
import websockets

ROOT = Path(__file__).resolve().parents[1]
STREAMS = {"macro": "channel=2&count=512", "orbital": "channel=1&count=2562"}


def summary(ms):
    ms = sorted(ms)

    def rank(q):
        return round(ms[max(0, math.ceil(q * len(ms)) - 1)], 1)

    return {"n": len(ms), "p50_ms": rank(0.5), "p95_ms": rank(0.95), "max_ms": rank(1.0)} if ms else {"n": 0}


async def measure(child, port, seconds, idle):
    def get(path):
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=600) as r:
            return json.load(r)

    def heads(health):
        return {w[0]: w[2] for w in health["worlds"]}

    def connect(name):
        uri = f"ws://127.0.0.1:{port}/ws?world=0&format=gns3&{STREAMS[name]}"
        return websockets.connect(uri, compression=None, open_timeout=600, ping_interval=None, max_size=None)

    while True:
        if child.poll() is not None:
            raise SystemExit(f"server exited with {child.returncode}")
        try:
            await asyncio.to_thread(get, "/api/health")
            break
        except OSError:
            await asyncio.sleep(0.1)
    # The newest lineage row whose organism is still alive.
    organism = None
    for row in (await asyncio.to_thread(get, "/api/phylogeny/0?limit=4096"))["rows"]:
        try:
            await asyncio.to_thread(get, f"/api/organism/0/{row['id']}")
            organism = row["id"]
            break
        except urllib.error.HTTPError:
            continue
    process = psutil.Process(child.pid)
    ms = {}
    ticks = {name: [] for name in STREAMS}
    sizes = {name: [] for name in STREAMS}
    rss = []
    before = heads(await asyncio.to_thread(get, "/api/health"))
    cpu = sum(process.cpu_times()[:2])
    start = time.monotonic()
    end = start + seconds

    async def requests(name, path):
        samples = ms.setdefault(name, [])
        while time.monotonic() < end:
            t = time.perf_counter()
            try:
                await asyncio.to_thread(get, path)
            except urllib.error.HTTPError as e:
                if e.code != 404:  # the organism may die during the run
                    raise
            samples.append((time.perf_counter() - t) * 1e3)
            await asyncio.sleep(0.25)

    async def first_frames(name):
        samples = ms.setdefault(f"{name}_first_frame", [])
        while time.monotonic() < end:
            t = time.perf_counter()
            async with connect(name) as ws:
                await ws.recv()
                samples.append((time.perf_counter() - t) * 1e3)
            await asyncio.sleep(0.5)

    async def frames(name):
        samples = ms.setdefault(f"{name}_frame_gap", [])
        async with connect(name) as ws:
            last = None
            while time.monotonic() < end:
                frame = await ws.recv()
                now = time.perf_counter()
                if last is not None:
                    samples.append((now - last) * 1e3)
                last = now
                sizes[name].append(len(frame))
                ticks[name].append(struct.unpack_from("<4sBBHIQI", frame)[5])

    async def memory():
        while time.monotonic() < end:
            rss.append(process.memory_info().rss)
            await asyncio.sleep(1)

    jobs = [memory()]
    if not idle:
        jobs += [requests("health", "/api/health"), requests("organism", f"/api/organism/0/{organism}")]
        jobs += [run(name) for run in (first_frames, frames) for name in STREAMS]
    await asyncio.gather(*jobs)
    after = heads(await asyncio.to_thread(get, "/api/health"))
    elapsed = time.monotonic() - start
    cpu = sum(process.cpu_times()[:2]) - cpu
    advanced = {world: after[world] - before[world] for world in after}
    return {
        "seconds": round(elapsed, 2),
        "ticks": advanced,
        "ticks_per_s": {world: round(n / elapsed, 3) for world, n in advanced.items()},
        "cpu_ms_per_tick": round(1e3 * cpu / max(1, sum(advanced.values())), 1),
        "latency": {name: summary(v) for name, v in ms.items()},
        "ticks_between_frames_max": {n: max((b - a for a, b in zip(t, t[1:])), default=None) for n, t in ticks.items()},
        "frame_bytes_max": {name: max(v, default=0) for name, v in sizes.items()},
        "rss_max_mb": round(max(rss) / 2**20, 1),
        "load_average": os.getloadavg(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bootstrap", type=Path, help="checkpoint (.gnsz) to start from")
    p.add_argument("--server", type=Path, default=ROOT / "target" / "release" / "world-server")
    p.add_argument("--seconds", type=float, default=60.0)
    p.add_argument("--forks", type=int, default=0)
    p.add_argument("--idle", action="store_true", help="no readers: tick rate and memory only")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    with tempfile.TemporaryDirectory(prefix="genesis-latency-") as folder:
        child = subprocess.Popen(
            [
                str(args.server.resolve()),
                *("--db", f"{folder}/w.sqlite", "--bootstrap", str(args.bootstrap.resolve())),
                *("--bind", f"127.0.0.1:{port}", "--forks", str(args.forks), "--checkpoints", folder),
            ],
            stdout=subprocess.DEVNULL,
        )
        try:
            result = asyncio.run(measure(child, port, args.seconds, args.idle))
        finally:
            child.send_signal(signal.SIGINT)
            try:
                child.wait(120)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
    text = json.dumps({"server": str(args.server), "checkpoint": args.bootstrap.name, **result}, indent=2)
    print(text)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
