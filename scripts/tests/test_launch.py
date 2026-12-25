"""Tests of scripts/launch.py that need no build: python3 -m unittest discover -s scripts/tests

The process tests start a small stand-in that listens like world-server does, prints the same line
and ends on SIGINT. It holds no world; launching the real server is not covered here."""
from __future__ import annotations

import contextlib
import io
import os
import signal
import socket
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
        for f in ("src/a.ts", "src/b.ts", "index.html", "dist/index.html"):
            (web / f).parent.mkdir(exist_ok=True)
            (web / f).write_text("x")
        old, new = time.time() - 100, time.time() + 100
        for p in web.rglob("*"):
            os.utime(p, (old, old))
        self.assertFalse(launch.web_is_stale(web))
        os.utime(web / "src/a.ts", (new, new))
        self.assertTrue(launch.web_is_stale(web))
        os.utime(web / "src/a.ts", (old, old))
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
    def test_an_existing_world_ignores_the_bootstrap(self):
        db = self.dir / "live.sqlite"
        db.write_bytes(b"world")
        a = launch.parse(["--db", str(db), "--bootstrap", str(self.dir / "none.gnsz")])
        with quiet():
            launch.prepare(a)
        self.assertIsNone(a.bootstrap)
        self.assertEqual(db.read_bytes(), b"world")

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
class Process(Folder):
    def setUp(self):
        super().setUp()
        self.binary = self.dir / "world server"
        self.binary.write_text(STAND_IN.format(python=sys.executable))
        self.binary.chmod(0o755)

    def start(self, *extra: str):
        cmd = [sys.executable, str(LAUNCH), "--data", str(self.dir), "--binary", str(self.binary), "--no-web", "--port", "0", *extra]
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.addCleanup(self.finish, p)
        return p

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

    def test_starts_and_stops_cleanly(self):
        for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            with self.subTest(number):
                p = self.start()
                url = self.ready(p)
                self.assertTrue(answers(url))
                p.send_signal(number)
                out, err = p.communicate(timeout=30)
                self.assertEqual((p.returncode, err), (0, ""), out)
                self.assertTrue((self.dir / "clean").exists())
                self.assertFalse(answers(url))
                (self.dir / "clean").unlink()

    def test_a_second_start_is_refused_and_changes_nothing(self):
        p = self.start()
        url = self.ready(p)
        _, err = self.start().communicate(timeout=30)
        self.assertIn(f"already open in another server at {url}", err)
        self.assertEqual(len((self.dir / "starts").read_text().splitlines()), 1)
        p.terminate()
        p.communicate(timeout=30)

    def test_a_second_interrupt_stops_a_hanging_server(self):
        (self.dir / "hang").touch()
        p = self.start()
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
        p = self.start()
        out, err = p.communicate(timeout=30)
        self.assertEqual(p.returncode, 1)
        self.assertIn("ended with exit code 1 before it was ready", err)
        self.assertNotIn("open http", out)

    @unittest.skipUnless(sys.platform == "linux", "parent-death signal is a Linux feature")
    def test_the_server_ends_with_a_killed_launcher(self):
        p = self.start()
        url = self.ready(p)
        p.kill()
        end = time.monotonic() + 20
        while answers(url) and time.monotonic() < end:
            time.sleep(0.05)
        self.assertFalse(answers(url))
        self.assertTrue((self.dir / "clean").exists())


if __name__ == "__main__":
    unittest.main()
