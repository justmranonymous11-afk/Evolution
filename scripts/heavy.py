#!/usr/bin/env python3
"""Cross-platform serialized heavy-compute lock runner (Windows + POSIX).
Prevents concurrent cargo/vite/soak/playwright runs and bounds Cargo build jobs."""
from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCK_PATH = Path(tempfile.gettempdir()) / "genesis_heavy.lock"


def say_waiting() -> None:
    print(f"[heavy] another build or run holds {LOCK_PATH}; waiting until it ends", file=sys.stderr, flush=True)


def acquire_lock(fh) -> None:
    if os.name == "nt":
        import msvcrt

        fh.seek(0)
        fh.write(b"1")
        fh.flush()
        said = False
        while True:
            try:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                return
            except OSError:
                if not said:
                    say_waiting()
                    said = True
                time.sleep(0.1)
    else:
        import fcntl

        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            say_waiting()
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)


def release_lock(fh) -> None:
    if os.name == "nt":
        import msvcrt

        try:
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
    else:
        import fcntl

        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass


def resolve_cmd(args: list[str], path_env: str) -> list[str]:
    if not args:
        return args
    cmd = args[0]
    if os.name == "nt":
        p = Path(cmd)
        if not p.suffix and (p.with_suffix(".exe").exists() or (ROOT / p.with_suffix(".exe")).exists()):
            return [str(p.with_suffix(".exe")), *args[1:]]
    found = shutil.which(cmd, path=path_env)
    if found:
        return [found, *args[1:]]
    return args


def check_windows_ac_power(cmd: list[str], env: dict[str, str]) -> int:
    """Refuse heavy CPU benchmarks on battery power unless GENESIS_ALLOW_BATTERY=1."""
    if os.name != "nt" or env.get("GENESIS_ALLOW_BATTERY") == "1":
        return 0
    if not any(arg in ("saturation-bench", "profile-8t") for arg in cmd):
        return 0
    import ctypes

    class SYSTEM_POWER_STATUS(ctypes.Structure):
        _fields_ = [
            ("ACLineStatus", ctypes.c_ubyte),
            ("BatteryFlag", ctypes.c_ubyte),
            ("BatteryLifePercent", ctypes.c_ubyte),
            ("SystemStatusFlag", ctypes.c_ubyte),
            ("BatteryLifeTime", ctypes.c_uint32),
            ("BatteryFullLifeTime", ctypes.c_uint32),
        ]

    status = SYSTEM_POWER_STATUS()
    if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)) and status.ACLineStatus == 0:
        print(
            "Refusing to run benchmark on battery power (ACLineStatus=0); "
            "plug in AC or set GENESIS_ALLOW_BATTERY=1",
            file=sys.stderr,
        )
        return 3
    return 0


class Command:
    """The command under the lock. A stop signal goes on to it, and the lock is kept until it has
    ended. A signal that comes while this script still waits for the lock ends the script."""

    def __init__(self):
        self.waiting = True
        self.child: subprocess.Popen | None = None
        self.stopped = 0
        for name in ("SIGINT", "SIGTERM", "SIGHUP"):
            number = getattr(signal, name, None)
            # A signal that is ignored, as SIGHUP is under nohup, stays ignored.
            if number is not None and signal.getsignal(number) is not signal.SIG_IGN:
                signal.signal(number, self.on_signal)

    def on_signal(self, number, _frame) -> None:
        self.stopped = number
        if self.waiting:
            raise SystemExit(128 + number)
        self.pass_on()

    def pass_on(self) -> None:
        # A Windows console tells every program itself.
        if self.child is not None and os.name != "nt":
            self.child.send_signal(self.stopped)

    def run(self, cmd: list[str], env: dict[str, str]) -> int:
        self.waiting = False
        self.child = subprocess.Popen(cmd, cwd=str(ROOT), env=env)
        if self.stopped:  # it came during the start
            self.pass_on()
        return self.child.wait()


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: heavy.py <command> [args...]", file=sys.stderr)
        return 2
    env = os.environ.copy()
    env.setdefault("CARGO_BUILD_JOBS", "4")
    env.setdefault("CARGO_TARGET_DIR", str(ROOT / "target"))
    env.setdefault("NODE_OPTIONS", "--max-old-space-size=4096")
    cargo_bin = Path.home() / ".cargo" / "bin"
    if cargo_bin.exists():
        env["PATH"] = str(cargo_bin) + os.pathsep + env.get("PATH", "")

    cmd = resolve_cmd(sys.argv[1:], env.get("PATH", ""))
    ac_rc = check_windows_ac_power(cmd, env)
    if ac_rc != 0:
        return ac_rc
    command = Command()
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCK_PATH, "a+b") as fh:
        acquire_lock(fh)
        try:
            return command.run(cmd, env)
        finally:
            release_lock(fh)


if __name__ == "__main__":
    raise SystemExit(main())
