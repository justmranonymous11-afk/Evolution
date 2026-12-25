"""Tests of scripts/launch.py that need no build: python3 -m unittest discover -s scripts/tests

The process tests start a small stand-in that listens like world-server does, prints the same line
and ends on SIGINT. It holds no world; launching the real server is not covered here."""
from __future__ import annotations

import contextlib
import io
import json
import os
import signal
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import launch  # noqa: E402

LAUNCH = Path(launch.__file__)
HEAVY = LAUNCH.with_name("heavy.py")
STAND_IN = """#!{python}
import http.server, json, pathlib, signal, sys
args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
db = pathlib.Path(args["--db"])
with db.with_name("starts").open("a") as f:
    f.write(json.dumps(args) + "\\n")
db.touch()
if db.with_name("fail").exists():
    sys.exit("stand-in: told to fail")
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps({{"worlds": [[0, "canonical", 1234, None]]}}).encode()
        self.send_response(200); self.end_headers(); self.wfile.write(body)
    def log_message(self, *_): pass
def stop(*_):
    db.with_name("clean").touch()
    if not db.with_name("hang").exists():
        sys.exit(0)
signal.signal(signal.SIGINT, stop)
host, port = args["--bind"].rsplit(":", 1)
server = http.server.HTTPServer((host, int(port)), Handler)
print(f"Listening on {{host}}:{{server.server_port}}", flush=True)
server.serve_forever()
"""
# Cargo that never finishes on its own, with a child of its own as rustc would be.
SLOW_CARGO = """#!{python}
import os, pathlib, signal, subprocess, sys
if {stubborn}:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
here = pathlib.Path(__file__).parent
(here / "new").write_text(f"{{os.getpid()}} {{child.pid}}")
(here / "new").rename(here / "pids")
while child.wait() != 0:
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
"""


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


def answers(url: str) -> bool:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url + "/api/health", timeout=5) as r:
            return r.status == 200
    except OSError:
        return False


class Arguments(unittest.TestCase):
    def test_the_default_is_this_computer_only(self):
        a = launch.parse([])
        self.assertEqual(a.host, "127.0.0.1")
        self.assertEqual(a.db, launch.ROOT / "run" / "live.sqlite")
        self.assertEqual(launch.parse(["--lan"]).host, "0.0.0.0")

    def test_contradictions_and_names_are_refused(self):
        bad = [["--lan", "--host", "127.0.0.1"], ["--db", "a", "--data", "b"], ["--no-web", "--static-dir", "x"],
               ["--host", "localhost"], ["--port", "70000"]]
        for argv in bad:
            with self.subTest(argv), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                launch.parse(argv)

    def test_the_command_keeps_paths_with_spaces_whole(self):
        a = launch.parse(["--data", "/a b/c d", "--binary", "/x y/world-server", "--static-dir", "/w w", "--bootstrap", "/k k/w.gnsz"])
        cmd = launch.command(a, 8081)
        self.assertEqual(cmd[0], os.path.abspath("/x y/world-server"))
        self.assertEqual(cmd[cmd.index("--db") + 1], os.path.abspath("/a b/c d/live.sqlite"))
        self.assertEqual(cmd[cmd.index("--bootstrap") + 1], os.path.abspath("/k k/w.gnsz"))
        self.assertEqual(cmd[cmd.index("--bind") + 1], "127.0.0.1:8081")

    def test_ipv6_addresses_are_bracketed(self):
        a = launch.parse(["--host", "::1", "--binary", "b"])
        self.assertIn("[::1]:9", launch.command(a, 9))
        self.assertEqual(launch.url_for(launch.local_host("::"), 9), "http://[::1]:9")


class Tools(unittest.TestCase):
    def test_versions(self):
        self.assertEqual(launch.version_of("v22.24.0\n"), (22, 24))
        self.assertEqual(launch.version_of("rustc 1.97.0 (abc 2026-06-30)"), (1, 97))
        self.assertEqual(launch.version_of("nothing"), (0, 0))

    def test_an_old_tool_is_named(self):
        done = subprocess.CompletedProcess([], 0, stdout="v18.2.0")
        with mock.patch.object(launch, "find_tool", return_value="node"), mock.patch.object(subprocess, "run", return_value=done):
            self.assertIn("node 18.2 is too old, 22.13 or later", launch.tool_fault("node", launch.NODE, ""))

    def test_missing_tools_are_all_listed(self):
        with mock.patch.object(launch.shutil, "which", return_value=None):
            faults = launch.missing_tools(server=True, web=True)
        for name in ("cargo", "rustc", "node", "npm"):
            self.assertTrue(any(f.startswith(name) for f in faults), name)
        self.assertEqual(launch.missing_tools(server=False, web=False), [])

    def test_the_binary_comes_from_the_messages_of_cargo(self):
        lines = ['{"reason":"compiler-artifact","target":{"name":"protocol"},"executable":null}', "warning: text",
                 '{"reason":"compiler-artifact","target":{"name":"world-server"},"executable":"/t t/world-server"}']
        self.assertEqual(launch.built_binary("\n".join(lines)), Path("/t t/world-server"))
        with self.assertRaises(launch.LaunchError):
            launch.built_binary(lines[0])


class Folder(unittest.TestCase):
    def setUp(self):
        holder = tempfile.TemporaryDirectory(prefix="genesis launch ")
        self.addCleanup(holder.cleanup)
        self.dir = Path(holder.name).resolve()


class WebBuild(Folder):
    def test_changes_additions_and_removals_make_it_stale(self):
        web = self.dir
        self.assertTrue(launch.web_is_stale(web))
        for f in ("src/a.ts", "src/b.ts", "public/font.woff2", "index.html", "dist/index.html"):
            (web / f).parent.mkdir(exist_ok=True)
            (web / f).write_text("x")
        old, new = time.time() - 100, time.time() + 100
        for p in web.rglob("*"):
            os.utime(p, (old, old))
        self.assertFalse(launch.web_is_stale(web))
        for f in ("src/a.ts", "public/font.woff2"):
            os.utime(web / f, (new, new))
            self.assertTrue(launch.web_is_stale(web), f)
            os.utime(web / f, (old, old))
        (web / "src/b.ts").unlink()
        self.assertTrue(launch.web_is_stale(web))


class Ports(unittest.TestCase):
    def test_a_busy_port_is_refused_or_avoided(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            s.listen()
            busy = s.getsockname()[1]
            self.assertFalse(launch.is_free("127.0.0.1", busy))
            with self.assertRaisesRegex(launch.LaunchError, f"port {busy} is in use"):
                launch.pick_port("127.0.0.1", busy)
            with mock.patch.object(launch, "DEFAULT_PORT", busy), quiet():
                self.assertNotEqual(launch.pick_port("127.0.0.1", None), busy)


class Worlds(Folder):
    def database(self, name: str, worlds: int) -> Path:
        """A file with the `worlds` table of world-server and nothing else."""
        db = self.dir / name
        with contextlib.closing(sqlite3.connect(db)) as c:
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("CREATE TABLE worlds(id INTEGER PRIMARY KEY)")
            c.executemany("INSERT INTO worlds VALUES(?)", [(i,) for i in range(worlds)])
            c.commit()
        return db

    def look(self, db: Path, bootstrap: Path) -> tuple[Path | None, str]:
        a = launch.parse(["--db", str(db), "--bootstrap", str(bootstrap)])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            launch.prepare(a)
            launch.look_at_world(a)
        return a.bootstrap, out.getvalue()

    def test_an_existing_world_ignores_the_bootstrap(self):
        db = self.database("live.sqlite", 1)
        before = db.read_bytes()
        bootstrap, said = self.look(db, self.dir / "none.gnsz")
        self.assertIsNone(bootstrap)
        self.assertIn("continuing the world", said)
        self.assertIn("--bootstrap is not used", said)
        self.assertEqual(db.read_bytes(), before)

    def test_a_database_without_a_world_still_gets_the_bootstrap(self):
        # What an interrupted first start leaves: nothing, a file, or a file with empty tables.
        w = self.dir / "w.gnsz"
        w.write_bytes(b"checkpoint")
        empty = self.dir / "empty.sqlite"
        empty.touch()
        for db in (self.dir / "absent.sqlite", empty, self.database("tables.sqlite", 0)):
            with self.subTest(db.name):
                bootstrap, said = self.look(db, w)
                self.assertEqual(bootstrap, w)
                self.assertIn(f"new world from {w}", said)
                self.assertNotIn("continuing", said)
                with self.assertRaisesRegex(launch.LaunchError, "checkpoint not found"):
                    self.look(db, self.dir / "none.gnsz")

    def test_a_database_that_another_program_has_open_is_refused(self):
        db = self.database("live.sqlite", 1)
        with contextlib.closing(sqlite3.connect(db)) as other:
            other.execute("SELECT * FROM worlds").fetchall()
            with self.assertRaisesRegex(launch.LaunchError, "open in another program"):
                launch.stored_worlds(db)
        self.assertEqual(launch.stored_worlds(db), 1)

    def test_an_unusable_file_or_folder_is_explained(self):
        text = self.dir / "text.sqlite"
        text.write_bytes(b"not a database, and longer than its header" * 9)
        with self.assertRaisesRegex(launch.LaunchError, "cannot be used as a world database"):
            launch.stored_worlds(text)
        with self.assertRaisesRegex(launch.LaunchError, "cannot write in the folder"):
            launch.WorldLock(text / "below a file" / "live.sqlite")

    def test_wrong_paths_are_reported_before_a_build(self):
        for argv in (["--bootstrap", "none.gnsz"], ["--binary", "none"], ["--static-dir", "none"], ["--db", str(self.dir)]):
            with self.subTest(argv), quiet(), self.assertRaises(launch.LaunchError):
                launch.prepare(launch.parse(["--data", str(self.dir), *argv] if argv[0] != "--db" else argv))
        self.assertEqual(list(self.dir.iterdir()), [])

    def test_one_server_per_database(self):
        db = self.dir / "live.sqlite"
        first = launch.WorldLock(db)
        first.announce("http://127.0.0.1:8080")
        with self.assertRaisesRegex(launch.LaunchError, "already open in another server at http://127.0.0.1:8080"):
            launch.WorldLock(db)
        launch.WorldLock(self.dir / "other.sqlite").release()
        first.release()
        launch.WorldLock(db).release()


@unittest.skipIf(launch.WINDOWS, "the stand-in is started through its first line")
class Started(Folder):
    """Starts the launcher as a program."""

    def setUp(self):
        super().setUp()
        self.binary = self.dir / "world server"
        self.binary.write_text(STAND_IN.format(python=sys.executable))
        self.binary.chmod(0o755)

    def start(self, *extra: str, **how):
        cmd = [sys.executable, str(LAUNCH), "--data", str(self.dir), "--no-web", "--port", "0", *extra]
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, **how)
        self.addCleanup(self.finish, p)
        return p

    def start_built(self, **how):
        return self.start("--binary", str(self.binary), **how)

    @staticmethod
    def finish(p):
        if p.poll() is None:
            p.kill()
        p.wait()
        p.stdout.close()
        p.stderr.close()

    def ready(self, p) -> str:
        for line in p.stdout:
            if " open http" in line:
                return line.split()[-1].removesuffix("/api/health")
        self.fail(p.stderr.read())


class Server(Started):
    def test_starts_and_stops_cleanly(self):
        for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            with self.subTest(number):
                p = self.start_built()
                url = self.ready(p)
                self.assertTrue(answers(url))
                p.send_signal(number)
                out, err = p.communicate(timeout=30)
                self.assertEqual((p.returncode, err), (0, ""), out)
                self.assertTrue((self.dir / "clean").exists())
                self.assertFalse(answers(url))
                (self.dir / "clean").unlink()

    def test_a_second_start_is_refused_and_changes_nothing(self):
        p = self.start_built()
        url = self.ready(p)
        _, err = self.start_built().communicate(timeout=30)
        self.assertIn(f"already open in another server at {url}", err)
        self.assertEqual(len((self.dir / "starts").read_text().splitlines()), 1)
        p.terminate()
        p.communicate(timeout=30)

    def test_a_second_interrupt_stops_a_hanging_server(self):
        (self.dir / "hang").touch()
        p = self.start_built()
        url = self.ready(p)
        p.send_signal(signal.SIGINT)
        while not (self.dir / "clean").exists():
            time.sleep(0.02)
        self.assertTrue(answers(url))
        p.send_signal(signal.SIGINT)
        out, _ = p.communicate(timeout=30)
        self.assertIn("by force", out)
        self.assertFalse(answers(url))

    def test_a_server_that_ends_early_is_an_error(self):
        (self.dir / "fail").touch()
        p = self.start_built()
        out, err = p.communicate(timeout=30)
        self.assertEqual(p.returncode, 1)
        self.assertIn("ended with exit code 1 before it was ready", err)
        self.assertNotIn("open http", out)

    @unittest.skipUnless(sys.platform == "linux", "parent-death signal is a Linux feature")
    def test_the_server_ends_with_a_killed_launcher(self):
        p = self.start_built()
        url = self.ready(p)
        p.kill()
        end = time.monotonic() + 20
        while answers(url) and time.monotonic() < end:
            time.sleep(0.05)
        self.assertFalse(answers(url))
        self.assertTrue((self.dir / "clean").exists())

    def test_nohup_is_respected(self):
        p = self.start_built(preexec_fn=lambda: signal.signal(signal.SIGHUP, signal.SIG_IGN))
        url = self.ready(p)
        p.send_signal(signal.SIGHUP)
        time.sleep(0.5)
        self.assertTrue(answers(url))
        p.terminate()
        out, err = p.communicate(timeout=30)
        self.assertEqual((p.returncode, err), (0, ""), out)


class Build(Started):
    """The default start with a stand-in for cargo and a build lock of its own."""

    def setUp(self):
        super().setUp()
        self.bin = self.dir / "bin"
        self.bin.mkdir()
        for tool in ("rustc", "cc"):
            self.tool(tool, "#!/bin/sh\necho rustc 1.99.0\n")
        # heavy.py keeps its lock in the folder for temporary files and prefers tools below HOME.
        self.env = {**os.environ, "PATH": f"{self.bin}{os.pathsep}{os.environ['PATH']}", "HOME": str(self.dir), "TMPDIR": str(self.dir)}
        self.lock = self.dir / "genesis_heavy.lock"

    def tool(self, name: str, text: str) -> None:
        (self.bin / name).write_text(text)
        (self.bin / name).chmod(0o755)

    def slow_cargo(self, stubborn: bool = False) -> None:
        self.tool("cargo", SLOW_CARGO.format(python=sys.executable, stubborn=stubborn))
        (self.bin / "pids").unlink(missing_ok=True)

    def building(self) -> list[int]:
        end = time.monotonic() + 30
        while not (self.bin / "pids").exists():
            self.assertLess(time.monotonic(), end)
            time.sleep(0.02)
        return [int(n) for n in (self.bin / "pids").read_text().split()]

    def assert_gone(self, pids: list[int]) -> None:
        def runs(pid: int) -> bool:
            # `ps` shows a program that has ended but was not collected yet as Z.
            state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
            return state != "" and not state.startswith("Z")

        self.assertEqual([p for p in pids if runs(p)], [])

    def test_the_built_server_is_started(self):
        message = json.dumps({"target": {"name": "world-server"}, "executable": str(self.binary)})
        self.tool("cargo", f"#!/bin/sh\necho '{message}'\n")
        p = self.start(env=self.env)
        self.assertTrue(answers(self.ready(p)))
        p.terminate()
        self.assertEqual(p.communicate(timeout=30)[1], "")

    def test_a_failed_build_is_an_error(self):
        self.tool("cargo", "#!/bin/sh\nexit 101\n")
        _, err = (p := self.start(env=self.env)).communicate(timeout=30)
        self.assertEqual(p.returncode, 1)
        self.assertIn("the build failed (exit code 101)", err)

    def test_a_signal_to_the_launcher_ends_the_whole_build(self):
        for number in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            with self.subTest(number):
                self.slow_cargo()
                p = self.start(env=self.env)
                pids = self.building()
                p.send_signal(number)
                out, err = p.communicate(timeout=30)
                self.assertEqual((p.returncode, err), (128 + number, ""), out)
                self.assertTrue(out.endswith("[launch] stopped\n"), out)
                self.assertNotIn("by force", out)
                self.assert_gone(pids)

    def test_a_second_signal_ends_a_build_that_hangs(self):
        self.slow_cargo(stubborn=True)
        p = self.start(env=self.env)
        pids = self.building()
        p.terminate()
        for line in p.stdout:
            if "stopping the build" in line:
                break
        time.sleep(0.5)
        self.assertIsNone(p.poll())
        p.terminate()
        out, _ = p.communicate(timeout=10)
        self.assertEqual(p.returncode, 143)
        self.assertIn("by force", out)
        self.assert_gone(pids)

    def test_a_busy_build_lock_is_named(self):
        import fcntl

        self.slow_cargo()
        with open(self.lock, "a+b") as other:
            fcntl.flock(other, fcntl.LOCK_EX)
            p = self.start(env=self.env)
            line = p.stderr.readline()
            self.assertIn(f"another build or run holds {self.lock}", line)
            p.send_signal(signal.SIGINT)
            _, err = p.communicate(timeout=30)
            self.assertEqual((p.returncode, err), (130, ""))
        self.assertFalse((self.bin / "pids").exists())

    def test_heavy_passes_signals_on_and_keeps_the_lock_until_then(self):
        import fcntl

        self.tool("work", f"#!{sys.executable}\nimport signal, sys, time\n"
                          "def stop(n, _): time.sleep(1); sys.exit(7)\n"
                          "signal.signal(signal.SIGTERM, stop); print('ready', flush=True); time.sleep(120)\n")
        p = subprocess.Popen([sys.executable, str(HEAVY), str(self.bin / "work")], env=self.env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.addCleanup(self.finish, p)
        self.assertEqual(p.stdout.readline(), "ready\n")
        p.terminate()
        time.sleep(0.3)
        with open(self.lock, "a+b") as other:
            with self.assertRaises(BlockingIOError):
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.assertEqual(p.communicate(timeout=30)[1], "")
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.assertEqual(p.returncode, 7)


if __name__ == "__main__":
    unittest.main()
