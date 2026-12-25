#!/usr/bin/env python3
"""Start the Genesis Engine with one command: python3 scripts/launch.py

Builds the server and the browser client when they are missing or out of date, starts the server on
this computer only, waits until it answers and prints the address. Ctrl-C stops it cleanly. An
existing world is always continued, never replaced. Needs Python 3.11 or later and nothing else
from Python; a build needs Rust, a C compiler and Node (see README.md)."""
from __future__ import annotations

import argparse
import contextlib
import ipaddress
import json
import os
import shutil
import signal
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WINDOWS = os.name == "nt"
DEFAULT_PORT = 8080
NODE = (22, 13)
RUST = (1, 89)
WEB_INPUTS = ("src", "public", "index.html", "package.json", "package-lock.json", "vite.config.ts", "tsconfig.json")
STOP_SECONDS = 90
BUILD_STOP_SECONDS = 15


class LaunchError(Exception):
    """A problem the user can act on; printed without a traceback."""


class Stopped(Exception):
    """A stop signal came before the server was started."""


def say(text: str) -> None:
    print(f"[launch] {text}", flush=True)


class StopRequest:
    """The first stop signal asks for a clean end, a second one for a quick end."""

    def __init__(self):
        self.stop, self.hurry = threading.Event(), threading.Event()
        self.number = 0
        for name in ("SIGINT", "SIGTERM", "SIGHUP", "SIGBREAK"):
            number = getattr(signal, name, None)
            # nohup ignores SIGHUP so that the server outlives the terminal; that is kept.
            if number is not None and not (name == "SIGHUP" and signal.getsignal(number) is signal.SIG_IGN):
                signal.signal(number, self._on_signal)

    def _on_signal(self, number, _frame) -> None:
        self.number = self.number or number
        (self.hurry if self.stop.is_set() else self.stop).set()

    def check(self) -> None:
        if self.stop.is_set():
            raise Stopped


# Tools and builds


def version_of(output: str) -> tuple[int, int]:
    """(major, minor) from the first word that looks like a version, such as `v22.24.0`."""
    for word in output.replace("v", " ").split():
        parts = word.split(".")
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
            return int(parts[0]), int(parts[1])
    return 0, 0


def tool_fault(name: str, needed: tuple[int, int] | None, hint: str) -> str | None:
    path = find_tool(name)
    if path is None:
        return f"{name} was not found. {hint}"
    if needed is None:
        return None
    try:
        out = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError) as e:
        return f"{path} does not run: {e}"
    have = version_of(out)
    if have < needed:
        return f"{name} {have[0]}.{have[1]} is too old, {needed[0]}.{needed[1]} or later is needed. {hint}"
    return None


def find_tool(name: str) -> str | None:
    # rustup installs here without always changing the PATH of an open terminal.
    cargo_bin = Path.home() / ".cargo" / "bin"
    return shutil.which(name) or shutil.which(name, path=str(cargo_bin))


def missing_tools(server: bool, web: bool) -> list[str]:
    faults = []
    if server:
        rust = "Install Rust from https://rustup.rs."
        faults += [tool_fault("cargo", None, rust), tool_fault("rustc", RUST, rust)]
        # On Windows cargo finds the Visual Studio build tools itself and says so if they are missing.
        if not WINDOWS and not any(shutil.which(c) for c in ("cc", "gcc", "clang")):
            faults.append("No C compiler (cc, gcc or clang) was found. It is needed for SQLite and Zstandard.")
    if web:
        node = "Install Node from https://nodejs.org."
        faults += [tool_fault("node", NODE, node), tool_fault("npm", None, node)]
    return [f for f in faults if f]


def run_build(cmd: list[str], cwd: Path, asked: StopRequest, capture: bool = False) -> str:
    """One build step. It gets a session of its own, so that a stop reaches everything it started."""
    asked.check()
    extra = {} if WINDOWS else {"start_new_session": True}
    if sys.platform == "linux":
        extra["preexec_fn"] = die_with_parent
    with tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as out:
        try:
            step = subprocess.Popen(cmd, cwd=cwd, stdin=subprocess.DEVNULL, stdout=out if capture else None, **extra)
        except OSError as e:
            raise LaunchError(f"{cmd[0]}: {e}") from e
        while step.poll() is None and not asked.stop.is_set():
            time.sleep(0.05)
        if asked.stop.is_set():
            say("stopping the build")
            end_build(step, asked.hurry)
            raise Stopped
        if step.returncode != 0:
            raise LaunchError(f"the build failed (exit code {step.returncode}): {' '.join(map(str, cmd))}")
        out.seek(0)
        return out.read()


def end_build(step: subprocess.Popen, hurry: threading.Event) -> None:
    """Returns when no program of the build step is left; forced after BUILD_STOP_SECONDS or a second signal."""

    def tell(number: int) -> bool:
        step.poll()  # collects the first program, which would count as running otherwise
        if WINDOWS:
            return step.returncode is None
        try:
            os.killpg(step.pid, number)
        except OSError:
            return False
        return True

    end = time.monotonic() + BUILD_STOP_SECONDS
    # A Windows console has passed the Ctrl-C to every program itself.
    running = tell(0 if WINDOWS else signal.SIGTERM)
    while running and time.monotonic() < end and not hurry.is_set():
        time.sleep(0.05)
        running = tell(0)
    if running:
        say("stopping it by force")
    if running and WINDOWS:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(step.pid)], capture_output=True)
    elif running:
        tell(signal.SIGKILL)
    step.wait()


def built_binary(messages: str) -> Path:
    """The executable that cargo reports, so that any target folder or profile setting is followed."""
    for line in messages.splitlines():
        if not line.startswith("{"):
            continue
        m = json.loads(line)
        if m.get("executable") and m.get("target", {}).get("name") == "world-server":
            return Path(m["executable"])
    raise LaunchError("cargo did not report a world-server binary")


def default_binary() -> Path:
    target = os.environ.get("CARGO_TARGET_DIR")
    folder = (ROOT / target) if target else ROOT / "target"
    return folder / "release" / ("world-server.exe" if WINDOWS else "world-server")


def build_server(asked: StopRequest) -> Path:
    say("checking the server build (the first build takes several minutes; --no-build skips this)")
    # heavy.py holds the lock that every build of this repository shares, and says when it waits for it.
    out = run_build(
        [sys.executable, str(ROOT / "scripts" / "heavy.py"), "cargo", "build", "--locked", "--release",
         "-p", "world-server", "--message-format=json-render-diagnostics"],
        ROOT,
        asked,
        capture=True,
    )
    return built_binary(out)


def newest(paths: list[Path]) -> float:
    """Latest change below the paths. Folders count too, so a removed file is noticed."""
    latest = 0.0
    for p in paths:
        if p.exists():
            latest = max([latest, p.stat().st_mtime, *(q.stat().st_mtime for q in p.rglob("*"))])
    return latest


def web_is_stale(web: Path) -> bool:
    page = web / "dist" / "index.html"
    return not page.exists() or page.stat().st_mtime < newest([web / f for f in WEB_INPUTS])


def packages_are_stale(web: Path) -> bool:
    mark = web / "node_modules" / ".package-lock.json"  # written by npm at the end of an install
    return not mark.exists() or mark.stat().st_mtime < (web / "package-lock.json").stat().st_mtime


def build_web(web: Path, asked: StopRequest) -> None:
    npm = find_tool("npm") or "npm"
    if packages_are_stale(web):
        say("installing the packages of the browser client")
        run_build([npm, "ci", "--no-audit", "--no-fund"], web, asked)
    say("building the browser client")
    run_build([npm, "run", "build"], web, asked)


# Address


def is_free(host: str, port: int) -> bool:
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as s:
        if WINDOWS:
            # Without this Windows lets two programs listen on one port.
            s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
        except OSError:
            return False
    return True


def pick_port(host: str, wanted: int | None) -> int:
    if wanted is not None:
        if wanted != 0 and not is_free(host, wanted):
            raise LaunchError(f"port {wanted} is in use on {host}. Choose another one, or leave out --port.")
        return wanted
    for port in range(DEFAULT_PORT, DEFAULT_PORT + 20):
        if is_free(host, port):
            if port != DEFAULT_PORT:
                say(f"port {DEFAULT_PORT} is in use, using {port}")
            return port
    return 0  # any free port; the server reports which


def lan_address() -> str | None:
    """The address other devices see. Connecting a datagram socket sends nothing."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))
            address = s.getsockname()[0]
        except OSError:
            return None
    return None if address.startswith("127.") or address == "0.0.0.0" else address


def url_for(host: str, port: int) -> str:
    return f"http://[{host}]:{port}" if ":" in host else f"http://{host}:{port}"


def local_host(host: str) -> str:
    """Where this computer reaches a server that listens on `host`."""
    return {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)


# The world


class WorldLock:
    """One launcher per database. The operating system releases it when the last holder ends."""

    def __init__(self, db: Path):
        self.path = db.with_name(db.name + ".lock")
        self.note = db.with_name(db.name + ".url")
        try:
            db.parent.mkdir(parents=True, exist_ok=True)
            self.file = open(self.path, "a+b")
        except OSError as e:
            raise LaunchError(f"cannot write in the folder {db.parent}: {e.strerror}") from e
        try:
            if WINDOWS:
                import msvcrt

                self.file.seek(0)
                msvcrt.locking(self.file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self.file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.file.close()
            try:
                at = f" at {self.note.read_text(encoding='utf-8').strip()}"
            except OSError:
                at = ""
            raise LaunchError(f"{db} is already open in another server{at}. Stop it first, or use --db for another world.") from None

    def announce(self, url: str) -> None:
        self.note.write_text(url + "\n", encoding="utf-8")

    def release(self) -> None:
        self.note.unlink(missing_ok=True)
        self.file.close()


def stored_worlds(db: Path) -> int:
    """How many worlds an existing database holds. An interrupted first start leaves one with none.

    Refuses a database that any other program has open, because world-server itself does not."""
    try:
        with contextlib.closing(sqlite3.connect(f"{db.as_uri()}?mode=rw", uri=True, timeout=1)) as c:
            c.execute("PRAGMA locking_mode=EXCLUSIVE")  # reading then fails unless nobody else is connected
            if c.execute("SELECT 1 FROM sqlite_master WHERE name='worlds'").fetchone() is None:
                return 0
            return c.execute("SELECT count(*) FROM worlds").fetchone()[0]
    except sqlite3.DatabaseError as e:
        if getattr(e, "sqlite_errorcode", 0) & 0xFF == sqlite3.SQLITE_BUSY:
            raise LaunchError(
                f"{db} is open in another program, such as a server that was started by hand. "
                "Stop it first, or use --db for another world."
            ) from None
        raise LaunchError(f"{db} cannot be used as a world database: {e}") from e


def die_with_parent():  # pragma: no cover - runs in the child
    """Linux: the program is asked to stop if the launcher itself is killed."""
    import ctypes

    ctypes.CDLL(None).prctl(1, signal.SIGINT)  # PR_SET_PDEATHSIG


def wait_for_health(url: str, server: subprocess.Popen, deadline: float, stop: threading.Event) -> dict | None:
    """The first answer, or None if a stop signal comes before it."""
    # A proxy from the environment must not see requests to this computer.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    while not stop.is_set():
        if server.poll() is not None:
            raise LaunchError(f"the server ended with exit code {server.returncode} before it answered")
        try:
            with opener.open(f"{url}/api/health", timeout=10) as r:
                return json.load(r)
        except (OSError, ValueError) as e:
            if time.monotonic() > deadline:
                raise LaunchError(f"no answer from {url}/api/health: {e}") from e
        time.sleep(0.2)
    return None


class Server:
    """The world-server process. Its output passes through; the address is read from it."""

    def __init__(self, cmd: list[str], lock: WorldLock):
        extra = {}
        if sys.platform == "linux":
            # The server keeps the lock too, so it holds even if the launcher is killed.
            extra = {"preexec_fn": die_with_parent, "pass_fds": (lock.file.fileno(),)}
        self.process = subprocess.Popen(
            cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", **extra
        )
        self.port: int | None = None
        self.listening = threading.Event()
        threading.Thread(target=self._relay, daemon=True).start()

    def _relay(self) -> None:
        for line in self.process.stdout:
            if line.startswith("Listening on "):
                self.port = int(line.rsplit(":", 1)[1])
                self.listening.set()
            else:
                print(line, end="", flush=True)

    def wait_until_listening(self, deadline: float, stop: threading.Event) -> None:
        started = time.monotonic()
        said, pause = started, 15.0
        while not self.listening.wait(0.1):
            if stop.is_set():
                return
            if self.process.poll() is not None:
                raise LaunchError(f"the server ended with exit code {self.process.returncode} before it was ready")
            now = time.monotonic()
            if now > deadline:
                raise LaunchError("the server was not ready within --timeout")
            if now - said > pause:
                said, pause = now, min(2 * pause, 300)
                say(f"loading the world for {now - started:.0f} s")

    def stop(self, hurry: threading.Event, by_user: bool = True) -> None:
        """Clean stop; a forced one after STOP_SECONDS or a second Ctrl-C. Committed ticks are safe in both."""
        end = time.monotonic() + STOP_SECONDS
        if not WINDOWS:
            self.process.send_signal(signal.SIGINT)
        elif not by_user:
            end = 0  # Windows passes only a real Ctrl-C to the server, and the console has done that
        while self.process.poll() is None and time.monotonic() < end and not hurry.is_set():
            time.sleep(0.05)
        if self.process.poll() is None:
            say("stopping the server by force; the committed ticks are kept")
            self.process.kill()
        self.process.wait()


# Command line


def parse(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build and start the Genesis Engine, then print its address.")
    p.add_argument("--db", type=Path, help="database of the world (default: run/live.sqlite in the repository)")
    p.add_argument("--data", type=Path, help="folder for live.sqlite, instead of --db")
    p.add_argument("--bootstrap", type=Path, metavar="FILE.gnsz", help="checkpoint that a NEW world starts from")
    p.add_argument("--port", type=int, help=f"port (default: the first free one from {DEFAULT_PORT})")
    where = p.add_mutually_exclusive_group()
    where.add_argument("--lan", action="store_true", help="let other devices in the local network connect")
    where.add_argument("--host", help="bind to this IP address (default: 127.0.0.1, this computer only)")
    p.add_argument("--binary", type=Path, help="use this world-server and build none")
    p.add_argument("--static-dir", type=Path, help="use this built browser client and build none")
    p.add_argument("--no-web", action="store_true", help="start without the browser client")
    p.add_argument("--no-build", action="store_true", help="use what is already built")
    p.add_argument("--checkpoints", type=Path, default=ROOT / "artifacts" / "qa_checkpoints", help="folder with the QA checkpoints")
    p.add_argument("--ticks-per-second", type=int, default=512, help="upper limit of the simulation speed (default: 512)")
    p.add_argument("--mem-budget", type=int, default=3500, metavar="MB", help="memory at which the server stops itself (default: 3500)")
    p.add_argument("--timeout", type=float, metavar="SECONDS", help="give up if the server is not ready by then (default: wait)")
    p.add_argument("--open", action="store_true", help="open the page in the default browser")
    a = p.parse_args(argv)
    if a.db and a.data:
        p.error("use --db or --data, not both")
    if a.no_web and a.static_dir:
        p.error("use --no-web or --static-dir, not both")
    if a.port is not None and not 0 <= a.port <= 65535:
        p.error("--port must be between 0 and 65535")
    if a.host is not None:
        try:
            ipaddress.ip_address(a.host)
        except ValueError:
            p.error("--host needs an IP address, such as 127.0.0.1")
    a.host = "0.0.0.0" if a.lan else a.host or "127.0.0.1"
    a.db = a.db or (a.data or ROOT / "run") / "live.sqlite"
    for name in ("db", "bootstrap", "binary", "static_dir", "checkpoints"):
        value = getattr(a, name)
        if value is not None:
            setattr(a, name, Path(os.path.abspath(value.expanduser())))
    return a


def prepare(a: argparse.Namespace) -> None:
    """Checks before anything is written or built, so that a wrong path is reported at once."""
    if a.db.is_dir():
        raise LaunchError(f"{a.db} is a folder; --db names a file, --data a folder")
    if not a.db.exists():
        check_bootstrap(a)
    if a.binary and not a.binary.is_file():
        raise LaunchError(f"server not found: {a.binary}")
    if a.static_dir and not (a.static_dir / "index.html").is_file():
        raise LaunchError(f"no index.html in {a.static_dir}")


def check_bootstrap(a: argparse.Namespace) -> None:
    if a.bootstrap and not a.bootstrap.is_file():
        raise LaunchError(f"checkpoint not found: {a.bootstrap}")


def look_at_world(a: argparse.Namespace) -> None:
    """Says what the start will do. The caller holds the WorldLock."""
    existed = a.db.exists()
    if existed and stored_worlds(a.db) > 0:
        say(f"continuing the world in {a.db}")
        say("the ticks since its last snapshot, up to 8,191, are repeated first")
        if a.bootstrap:
            say("--bootstrap is not used: this world exists already. Use --db with a new name to start another one.")
            a.bootstrap = None
        return
    check_bootstrap(a)
    if existed:
        say("the database is there but holds no world yet, as after a first start that was interrupted")
    say(f"new world from {a.bootstrap or 'tick 0'} in {a.db}")


def provide(a: argparse.Namespace, asked: StopRequest) -> None:
    """Fills in `binary` and `static_dir`, building what is missing or out of date."""
    web = ROOT / "web-client"
    make_server = a.binary is None and not a.no_build
    make_web = a.static_dir is None and not a.no_web and not a.no_build and web_is_stale(web)
    faults = missing_tools(make_server, make_web)
    if faults:
        raise LaunchError("cannot build:\n  " + "\n  ".join(faults))
    if a.binary is None:
        a.binary = build_server(asked) if make_server else default_binary()
        if not a.binary.is_file():
            raise LaunchError(f"no built server at {a.binary}. Leave out --no-build, or name one with --binary.")
    if make_web:
        build_web(web, asked)
    if a.static_dir is None and not a.no_web:
        a.static_dir = web / "dist"
        if not (a.static_dir / "index.html").is_file():
            raise LaunchError("no built browser client. Leave out --no-build, or use --no-web.")
        if a.no_build and web_is_stale(web):
            say("the browser client is older than its sources")


def command(a: argparse.Namespace, port: int) -> list[str]:
    host = f"[{a.host}]" if ":" in a.host else a.host
    cmd = [str(a.binary), "--db", str(a.db), "--checkpoints", str(a.checkpoints), "--bind", f"{host}:{port}",
           "--ticks-per-second", str(a.ticks_per_second), "--mem-budget", str(a.mem_budget)]
    if a.bootstrap:
        cmd += ["--bootstrap", str(a.bootstrap)]
    if a.static_dir:
        cmd += ["--static-dir", str(a.static_dir)]
    return cmd


def announce(a: argparse.Namespace, port: int, health: dict) -> str:
    url = url_for(local_host(a.host), port)
    page = f"{url}/" if a.static_dir else f"{url}/api/health"
    for number, name, tick, fault in health["worlds"]:
        say(f"world {number} ({name}) at tick {tick:,}" + (f", stopped: {fault}" if fault else ""))
    say(f"open {page}")
    if a.host in ("0.0.0.0", "::"):
        other = lan_address()
        if other:
            say(f"from other devices: {url_for(other, port)}/")
        say("everyone in this network can now watch and change the worlds; there is no password")
    say("Ctrl-C stops the server")
    return page


def main(argv: list[str] | None = None) -> int:
    if sys.version_info < (3, 11):
        print("Python 3.11 or later is needed", file=sys.stderr)
        return 1
    a = parse(argv)
    asked = StopRequest()  # before the first program is started
    stop = asked.stop
    server = lock = None
    try:
        prepare(a)
        lock = WorldLock(a.db)
        look_at_world(a)
        if a.port:
            pick_port(a.host, a.port)  # a busy port is reported before the build
        provide(a, asked)
        port = pick_port(a.host, a.port)
        asked.check()
        deadline = time.monotonic() + a.timeout if a.timeout else float("inf")
        server = Server(command(a, port), lock)
        server.wait_until_listening(deadline, stop)
        if not stop.is_set():
            url = url_for(local_host(a.host), server.port)
            health = wait_for_health(url, server.process, deadline, stop)
            if health is not None:
                lock.announce(url)
                page = announce(a, server.port, health)
                if a.open:
                    webbrowser.open(page)
        while not stop.is_set():
            if server.process.poll() is not None:
                code = server.process.returncode
                raise LaunchError(f"the server ended by itself with exit code {code}")
            time.sleep(0.1)
        say("stopping")
        server.stop(asked.hurry)
        code = server.process.returncode
        # A server that is still loading ends on the signal itself. It may leave a database without a
        # world, which the next start then fills.
        say("stopped" if code in (0, -signal.SIGINT) else f"the server ended with exit code {code}")
        return 0
    except Stopped:
        say("stopped")
        return 128 + asked.number
    except LaunchError as e:
        print(f"[launch] {e}", file=sys.stderr)
        return 1
    finally:
        if server is not None and server.process.poll() is None:
            server.stop(asked.hurry, by_user=False)
        if lock is not None:
            lock.release()


if __name__ == "__main__":
    raise SystemExit(main())
