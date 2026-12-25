#!/usr/bin/env python3
"""Run the launcher and the container for real and write OUT/packaging.json for scripts/assess.py.

  python3 scripts/packaging_evidence.py --out DIR [--part launcher|container]
          [--binary FILE] [--bootstrap FILE.gnsz]

Works in a temporary folder and under its own container project name, so no existing world, image tag
or volume is touched. A part that cannot run here is recorded with the reason and no checks, which
assess.py counts as unverified. Standard library only."""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAUNCH = ROOT / "scripts" / "launch.py"
PROJECT = "genesis-evidence"


def get(url: str) -> tuple[int, bytes]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url, timeout=30) as r:
        return r.status, r.read()


def head_tick(url: str) -> int:
    return json.loads(get(f"{url}/api/health")[1])["worlds"][0][2]


def page_works(url: str) -> bool:
    """The page and every script and style it names are served."""
    status, page = get(f"{url}/")
    parts = re.findall(rb'(?:src|href)="(?:\./)?(assets/[^"]+)"', page)
    return status == 200 and b"<canvas" in page and len(parts) > 0 and all(get(f"{url}/{p.decode()}")[0] == 200 for p in parts)


def advances(url: str, seconds: float = 120) -> bool:
    first, end = head_tick(url), time.monotonic() + seconds
    while time.monotonic() < end:
        if head_tick(url) > first:
            return True
        time.sleep(0.5)
    return False


# Launcher


class Launched:
    def __init__(self, *args: str):
        self.process = subprocess.Popen(
            [sys.executable, str(LAUNCH), *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        self.lines: list[str] = []

    def url(self) -> str | None:
        for line in self.process.stdout:
            self.lines.append(line.rstrip())
            if " open http" in line:
                return line.split()[-1].rstrip("/")
        return None

    def stop(self) -> int:
        self.process.send_signal(signal.SIGINT)
        self.lines += self.process.communicate(timeout=180)[0].splitlines()
        return self.process.returncode


def launcher_checks(binary: Path | None, bootstrap: Path | None) -> dict:
    checks: dict[str, bool] = {}
    with tempfile.TemporaryDirectory(prefix="genesis packaging ") as folder:  # with a space on purpose
        common = ["--data", str(Path(folder) / "my world")]
        if binary:
            common += ["--binary", str(binary)]
        one = Launched(*common, *(["--bootstrap", str(bootstrap)] if bootstrap else []))
        started = [one]
        try:
            url = one.url()
            checks["ready"] = url is not None
            if url is None:
                return {"checks": checks, "log": one.lines}
            checks["this_computer_only"] = url.startswith("http://127.0.0.1:")
            checks["page_served"] = page_works(url)
            checks["world_advances"] = advances(url)
            second = subprocess.run([sys.executable, str(LAUNCH), *common], capture_output=True, text=True, timeout=1800)
            checks["second_start_refused"] = second.returncode == 1 and "already open in another server" in second.stderr
            port = url.rsplit(":", 1)[1]
            other = ["--data", str(Path(folder) / "other"), *common[2:], "--port", port]
            busy = subprocess.run([sys.executable, str(LAUNCH), *other], capture_output=True, text=True, timeout=1800)
            checks["busy_port_refused"] = busy.returncode == 1 and f"port {port} is in use" in busy.stderr
            before = head_tick(url)
            checks["clean_stop"] = one.stop() == 0 and one.lines[-1] == "[launch] stopped"
            again = Launched(*common)
            started.append(again)
            url = again.url()
            checks["world_continues"] = url is not None and head_tick(url) >= before
            checks["clean_stop_again"] = again.stop() == 0
            return {"checks": checks, "log": one.lines + again.lines, "ticks": [before, head_from(again.lines)]}
        finally:
            for p in started:
                if p.process.poll() is None:
                    p.stop()


def head_from(lines: list[str]) -> int | None:
    """The tick at which a launch continued, from its own report."""
    m = next((m for line in lines if (m := re.search(r"at tick ([\d,]+)", line))), None)
    return int(m[1].replace(",", "")) if m else None


# Container


def docker(*args: str, env: dict | None = None, timeout: float = 7200) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", *args], cwd=ROOT, env={**os.environ, **(env or {})}, capture_output=True, text=True, timeout=timeout)


def container_checks(build: bool) -> dict:
    try:
        info = docker("version", "--format", "{{.Server.Version}}", timeout=60)
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"checks": {}, "docker_daemon_available": False, "reason": f"docker cannot be run: {e}"}
    if info.returncode != 0:
        return {"checks": {}, "docker_daemon_available": False, "reason": "no docker daemon answers"}
    result: dict = {"docker_daemon_available": True, "docker_version": info.stdout.strip()}
    if not build:
        result["incomplete"] = "the image was not built in this run"
    checks: dict[str, bool] = {}
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = str(s.getsockname()[1])
    env = {"GENESIS_PORT": port}
    compose = ("compose", "-p", PROJECT)
    url = f"http://127.0.0.1:{port}"
    try:
        if build:
            done = docker(*compose, "build", env=env)
            checks["image_builds"] = done.returncode == 0
            if done.returncode != 0:
                return {**result, "checks": checks, "log": done.stderr.splitlines()[-30:]}
        up = docker(*compose, "up", "-d", "--no-build", "--wait", "--wait-timeout", "900", env=env)
        checks["healthy"] = up.returncode == 0
        if up.returncode != 0:
            return {**result, "checks": checks, "log": (up.stderr + docker(*compose, "logs", env=env).stdout).splitlines()[-40:]}
        name = docker(*compose, "ps", "-q", "genesis", env=env).stdout.strip()
        checks["page_served"] = page_works(url)
        checks["checkpoints_listed"] = len(json.loads(get(f"{url}/api/qa/checkpoints")[1])) > 0
        checks["world_advances"] = advances(url)
        checks["not_root"] = docker("exec", name, "id", "-u").stdout.strip() not in ("", "0")
        before = head_tick(url)
        docker(*compose, "stop", env=env)
        checks["clean_stop"] = docker("inspect", "-f", "{{.State.ExitCode}}", name).stdout.strip() == "0"
        docker(*compose, "down", env=env)
        checks["starts_again"] = docker(*compose, "up", "-d", "--no-build", "--wait", "--wait-timeout", "900", env=env).returncode == 0
        after = head_tick(url)
        checks["world_continues_in_a_new_container"] = after >= before > 0
        size = docker("image", "inspect", "-f", "{{.Size}}", "genesis-engine").stdout.strip()
        return {**result, "checks": checks, "ticks": [before, after], "image_bytes": int(size)}
    finally:
        docker(*compose, "down", "--volumes", env=env)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--part", choices=("launcher", "container"), help="run one part and keep the other from the file")
    p.add_argument("--binary", type=Path, help="world-server for the launcher (default: build it)")
    p.add_argument("--bootstrap", type=Path, help="checkpoint for the launcher's world (default: a new world)")
    p.add_argument("--no-image-build", action="store_true", help="use the image genesis-engine as it is; assess.py then counts the container as unverified")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / "packaging.json"
    record = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    parts = {
        "launcher": lambda: launcher_checks(a.binary, a.bootstrap),
        "container": lambda: container_checks(not a.no_image_build),
    }
    for name, run in parts.items():
        if a.part in (None, name):
            record[name] = {**run(), "commit": commit, "platform": sys.platform}
            path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    for name in parts:
        part = record.get(name, {"checks": {}, "reason": "not run"})
        record[name] = part
        print(name, json.dumps(part["checks"]) if part["checks"] else f"not run: {part['reason']}")
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return 0 if all(r["checks"] and all(r["checks"].values()) for r in record.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
