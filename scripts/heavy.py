#!/usr/bin/env python3
"""Cross-platform serialized heavy-compute lock runner (Windows + POSIX).
Prevents concurrent cargo/vite/soak/playwright runs and bounds Cargo build jobs."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCK_PATH = Path(tempfile.gettempdir()) / "genesis_heavy.lock"


def acquire_lock(fh) -> None:
    if os.name == "nt":
        import msvcrt

        fh.seek(0)
        fh.write(b"1")
        fh.flush()
        while True:
            try:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                return
            except OSError:
                time.sleep(0.1)
    else:
        import fcntl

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
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCK_PATH, "a+b") as fh:
        acquire_lock(fh)
        try:
            proc = subprocess.run(cmd, cwd=str(ROOT), env=env)
            return proc.returncode
        finally:
            release_lock(fh)


if __name__ == "__main__":
    raise SystemExit(main())
