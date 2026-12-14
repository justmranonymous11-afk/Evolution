#!/usr/bin/env python3
"""AC-power, thermal-settle, and Windows Defender-aware benchmark wrapper.

Prevents two recurring failure modes during Windows saturation profiling:
1. First-run on-execute Windows Defender (MsMpEng) scans contaminating timings
   mid-benchmark (handled by pre-warming the binary with `--help` and waiting
   for MsMpEng CPU% to drop below threshold before starting measurement).
2. Chaining separate manual timer turns for short cooldowns/retries (handled
   inside one bounded runner invocation with structured telemetry).

Exit codes:
  0 - Clean benchmark completed (AC online or --allow-battery, pre/post MsMpEng & Utility <= threshold)
  1 - Benchmark execution failed (or child's non-zero exit code), invalid --exe/--out path, or invalid JSON output
  2 - Invalid CLI arguments (argparse validation)
  3 - Battery power detected (ACLineStatus == 0)
  4 - Host stayed contended or AC/Defender/Utility/BgCPU telemetry unavailable/exceeded after retries / timeout
  5 - Clean host telemetry, but saturation-bench reported passed=false
"""
from __future__ import annotations

import argparse
import ctypes
from datetime import datetime, timezone
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def ac_is_ok(ac_line_status: int, allow_battery: bool) -> bool:
    return allow_battery or ac_line_status == 1


def defender_is_ok(def_pct: float, defender_max_pct: float) -> bool:
    return math.isfinite(def_pct) and 0.0 <= def_pct <= defender_max_pct


def utility_is_ok(util_pct: float, utility_max_pct: float) -> bool:
    return utility_max_pct <= 0.0 or (math.isfinite(util_pct) and 0.0 <= util_pct <= utility_max_pct)


def bg_cpu_is_ok(bg_pct: float, bg_max_pct: float) -> bool:
    return bg_max_pct <= 0.0 or (math.isfinite(bg_pct) and 0.0 <= bg_pct <= bg_max_pct)


def perf_is_idle(util_pct: float) -> bool:
    return math.isfinite(util_pct) and 0.0 <= util_pct < 5.0


def perf_is_ok(perf_pct: float, min_perf_pct: float, util_pct: float = -1.0) -> bool:
    if min_perf_pct <= 0.0:
        return True
    if not math.isfinite(perf_pct) or perf_pct < 0.0:
        return False
    if perf_is_idle(util_pct):
        # Windows AC idle P-states normally drop to ~65-85% when Utility < 5%,
        # but hard thermal/power throttling below 50% must still be rejected.
        return perf_pct >= min(50.0, min_perf_pct)
    return perf_pct >= min_perf_pct


def save_unique_contended(payload_path: Path, out_path: Path, attempt: int) -> Path:
    fd, raw_path = tempfile.mkstemp(
        prefix=f"{out_path.stem}_contended_{attempt}_",
        suffix=out_path.suffix,
        dir=str(out_path.parent),
    )
    os.close(fd)
    contended_path = Path(raw_path)
    try:
        payload_path.replace(contended_path)
    except Exception:
        if contended_path.exists():
            contended_path.unlink()
        raise
    return contended_path


def get_ac_line_status() -> int:
    """Return Windows ACLineStatus (0=battery, 1=AC, 255=unknown).

    Returns 255 on non-Windows hosts because AC status is unmeasured; pass --allow-battery to bypass.
    """
    if os.name != "nt":
        return 255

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
    if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
        return int(status.ACLineStatus)
    return 255


_WIN32_INIT = False
_PDH = None
_K32 = None
_FILETIME_CLS = None
_PDH_VAL_CLS = None

_PDH_FMT_DOUBLE = 0x00000200
_PDH_VALID_STATUS = {0x00000000, 0x00000001}
_PDH_NO_INSTANCE_CODES = {0x800007D0, 0x800007D1, 0x800007D5, 0xC0000BB8, 0xC0000BB9}


def _utc_iso() -> str:
    return datetime.now(timezone.utc).strftime("%H:%M:%S.%f")[:-3] + "Z"


def _ensure_win32() -> bool:
    global _WIN32_INIT, _PDH, _K32, _FILETIME_CLS, _PDH_VAL_CLS
    if os.name != "nt":
        return False
    if _WIN32_INIT:
        return True
    from ctypes import wintypes

    class FILETIME(ctypes.Structure):
        _fields_ = [("dwLowDateTime", wintypes.DWORD), ("dwHighDateTime", wintypes.DWORD)]

    class PDH_FMT_COUNTERVALUE(ctypes.Structure):
        _fields_ = [("CStatus", wintypes.DWORD), ("doubleValue", ctypes.c_double)]

    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.argtypes = []
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.GetSystemTimes.argtypes = [
        ctypes.POINTER(FILETIME),
        ctypes.POINTER(FILETIME),
        ctypes.POINTER(FILETIME),
    ]
    k32.GetSystemTimes.restype = wintypes.BOOL
    k32.GetProcessTimes.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(FILETIME),
        ctypes.POINTER(FILETIME),
        ctypes.POINTER(FILETIME),
        ctypes.POINTER(FILETIME),
    ]
    k32.GetProcessTimes.restype = wintypes.BOOL

    pdh = ctypes.windll.pdh
    pdh.PdhOpenQueryW.argtypes = [wintypes.LPCWSTR, ctypes.c_size_t, ctypes.POINTER(wintypes.HANDLE)]
    pdh.PdhOpenQueryW.restype = wintypes.DWORD
    pdh.PdhAddEnglishCounterW.argtypes = [
        wintypes.HANDLE,
        wintypes.LPCWSTR,
        ctypes.c_size_t,
        ctypes.POINTER(wintypes.HANDLE),
    ]
    pdh.PdhAddEnglishCounterW.restype = wintypes.DWORD
    pdh.PdhCollectQueryData.argtypes = [wintypes.HANDLE]
    pdh.PdhCollectQueryData.restype = wintypes.DWORD
    pdh.PdhGetFormattedCounterValue.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.POINTER(PDH_FMT_COUNTERVALUE),
    ]
    pdh.PdhGetFormattedCounterValue.restype = wintypes.DWORD
    pdh.PdhCloseQuery.argtypes = [wintypes.HANDLE]
    pdh.PdhCloseQuery.restype = wintypes.DWORD

    _FILETIME_CLS = FILETIME
    _PDH_VAL_CLS = PDH_FMT_COUNTERVALUE
    _K32 = k32
    _PDH = pdh
    _WIN32_INIT = True
    return True


def _filetime_to_100ns(ft) -> int:
    return (int(ft.dwHighDateTime) << 32) | int(ft.dwLowDateTime)


def read_system_times() -> tuple[int, int, int] | None:
    if not _ensure_win32():
        return None
    idle, kern, user = _FILETIME_CLS(), _FILETIME_CLS(), _FILETIME_CLS()
    if not _K32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kern), ctypes.byref(user)):
        return None
    return _filetime_to_100ns(idle), _filetime_to_100ns(kern), _filetime_to_100ns(user)


def read_process_cpu_100ns(handle) -> int:
    if not _ensure_win32() or handle is None:
        return -1
    c_t, e_t, k_t, u_t = _FILETIME_CLS(), _FILETIME_CLS(), _FILETIME_CLS(), _FILETIME_CLS()
    if not _K32.GetProcessTimes(handle, ctypes.byref(c_t), ctypes.byref(e_t), ctypes.byref(k_t), ctypes.byref(u_t)):
        return -1
    return _filetime_to_100ns(k_t) + _filetime_to_100ns(u_t)


class _PdhSession:
    def __init__(self) -> None:
        from ctypes import wintypes

        self.q = wintypes.HANDLE()
        rc = _PDH.PdhOpenQueryW(None, 0, ctypes.byref(self.q)) & 0xFFFFFFFF
        if rc != 0:
            raise OSError(f"PdhOpenQueryW failed: 0x{rc:08x}")
        self.util_h, self.util_add = self._add(r"\Processor Information(_Total)\% Processor Utility")
        self.perf_h, self.perf_add = self._add(r"\Processor Information(_Total)\% Processor Performance")
        self.freq_h, self.freq_add = self._add(r"\Processor Information(_Total)\Processor Frequency")
        self.def0_h, self.def0_add = self._add(r"\Process(MsMpEng)\% Processor Time")
        self.def1_h, self.def1_add = self._add(r"\Process(MsMpEng#1)\% Processor Time")

    def _add(self, path: str) -> tuple[object, int]:
        from ctypes import wintypes

        h = wintypes.HANDLE()
        rc = _PDH.PdhAddEnglishCounterW(self.q, path, 0, ctypes.byref(h)) & 0xFFFFFFFF
        return (h if rc == 0 else None), rc

    def collect(self) -> bool:
        return (_PDH.PdhCollectQueryData(self.q) & 0xFFFFFFFF) == 0

    def _read_one(self, h, add_rc: int, allow_no_inst: bool = False) -> float:
        if h is None:
            if allow_no_inst and add_rc in _PDH_NO_INSTANCE_CODES:
                return 0.0
            return -1.0
        val = _PDH_VAL_CLS()
        rc = _PDH.PdhGetFormattedCounterValue(h, _PDH_FMT_DOUBLE, None, ctypes.byref(val)) & 0xFFFFFFFF
        cstatus = val.CStatus & 0xFFFFFFFF
        if allow_no_inst and (rc in _PDH_NO_INSTANCE_CODES or cstatus in _PDH_NO_INSTANCE_CODES):
            return 0.0
        if rc != 0 or cstatus not in _PDH_VALID_STATUS:
            return -1.0
        v = float(val.doubleValue)
        if not math.isfinite(v) or v < 0.0:
            return -1.0
        return v

    def read_values(self) -> tuple[float, float, float, float]:
        d0 = self._read_one(self.def0_h, self.def0_add, allow_no_inst=True)
        d1 = self._read_one(self.def1_h, self.def1_add, allow_no_inst=True)
        d = -1.0 if d0 < 0.0 else (d0 if d1 < 0.0 else d0 + d1)
        u = self._read_one(self.util_h, self.util_add)
        p = self._read_one(self.perf_h, self.perf_add)
        f = self._read_one(self.freq_h, self.freq_add)
        return d, u, p, f

    def close(self) -> None:
        if getattr(self, "q", None):
            _PDH.PdhCloseQuery(self.q)
            self.q = None


def sample_host_telemetry(interval_s: float = 1.0) -> tuple[int, float, float, float, float]:
    """Sample `(ac_line_status, msmpeng_cpu_pct, total_cpu_utility_pct, proc_perf_pct, proc_freq_mhz)` in-process via Win32 PDH.

    On non-Windows hosts, returns `(255, 0.0, -1.0, -1.0, -1.0)` because AC status is unmeasured
    (`--allow-battery` governs acceptance), Defender is absent, and Windows performance counters
    are unavailable.
    """
    ac = get_ac_line_status()
    if not _ensure_win32():
        return ac, 0.0, -1.0, -1.0, -1.0

    sess = None
    try:
        sess = _PdhSession()
        if not sess.collect():
            return ac, -1.0, -1.0, -1.0, -1.0
        time.sleep(max(0.25, interval_s))
        if not sess.collect():
            return ac, -1.0, -1.0, -1.0, -1.0
        d, u, p, f = sess.read_values()
        return ac, d, u, p, f
    except Exception:
        return ac, -1.0, -1.0, -1.0, -1.0
    finally:
        if sess is not None:
            sess.close()


def sample_post_telemetry_settled(
    settle_s: float = 1.0,
    interval_s: float = 1.0,
) -> tuple[int, list[dict[str, object]]]:
    """Capture immediate ACLineStatus, discard `[0, settle_s]` post-exit settling interval, then collect 2 fixed 1s PDH windows."""
    ac = get_ac_line_status()
    if not _ensure_win32():
        return ac, [
            {"rel_start": 0.0, "rel_end": 0.0, "utc_start": "", "utc_end": "", "def": 0.0, "util": -1.0, "perf": -1.0, "freq": -1.0},
            {"rel_start": 0.0, "rel_end": 0.0, "utc_start": "", "utc_end": "", "def": 0.0, "util": -1.0, "perf": -1.0, "freq": -1.0},
        ]

    sess = None
    try:
        t_ref = time.monotonic()
        sess = _PdhSession()
        if not sess.collect():
            return ac, []
        time.sleep(max(0.25, settle_s))
        if not sess.collect():
            return ac, []
        t_prev = time.monotonic() - t_ref
        u_prev = _utc_iso()
        windows: list[dict[str, object]] = []
        for _ in range(2):
            time.sleep(max(0.25, interval_s))
            if not sess.collect():
                return ac, windows
            t_cur = time.monotonic() - t_ref
            u_cur = _utc_iso()
            d, u, p, f = sess.read_values()
            windows.append(
                {
                    "rel_start": t_prev,
                    "rel_end": t_cur,
                    "utc_start": u_prev,
                    "utc_end": u_cur,
                    "def": d,
                    "util": u,
                    "perf": p,
                    "freq": f,
                }
            )
            t_prev, u_prev = t_cur, u_cur
        return ac, windows
    except Exception:
        return ac, []
    finally:
        if sess is not None:
            sess.close()


def wait_for_quiet_ac(
    *,
    min_settle_s: float,
    max_wait_s: float,
    defender_max_pct: float,
    utility_max_pct: float = 0.0,
    min_perf_pct: float = 0.0,
    allow_battery: bool,
    quiet_streak_needed: int = 2,
) -> tuple[int, float, float, float, float, int]:
    """Wait until min_settle_s elapses AND AC is online (unless allow_battery) AND MsMpEng/Utility/Perf satisfy thresholds."""
    start = time.monotonic()
    deadline = start + max(min_settle_s, max_wait_s)
    streak = 0
    while True:
        ac, def_pct, util_pct, perf_pct, freq_mhz = sample_host_telemetry()
        elapsed = time.monotonic() - start
        if ac == 0 and not allow_battery:
            return ac, def_pct, util_pct, perf_pct, freq_mhz, 3
        ac_ok = ac_is_ok(ac, allow_battery)
        defender_ok = defender_is_ok(def_pct, defender_max_pct)
        utility_ok = utility_is_ok(util_pct, utility_max_pct)
        perf_ok = perf_is_ok(perf_pct, min_perf_pct, util_pct)
        if ac_ok and defender_ok and utility_ok and perf_ok:
            streak += 1
        else:
            streak = 0
        if elapsed >= min_settle_s and streak >= quiet_streak_needed:
            return ac, def_pct, util_pct, perf_pct, freq_mhz, 0
        if time.monotonic() >= deadline:
            return ac, def_pct, util_pct, perf_pct, freq_mhz, 4
        remaining_settle = max(0.0, min_settle_s - elapsed)
        step = min(5.0, max(1.0, remaining_settle)) if streak >= quiet_streak_needed else 3.0
        time.sleep(step)


def warm_binary_for_scanner(exe: Path) -> None:
    """Invoke `<exe> --help` once so any first-run OS PE scan starts prior to timing."""
    try:
        subprocess.run(
            [str(exe), "--help"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=20,
            check=False,
        )
    except Exception:
        pass


def _reject_json_constant(token: str) -> object:
    raise ValueError(f"non-standard JSON constant: {token}")


def summarize_json(path: Path) -> dict[str, object]:
    data = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
    if not isinstance(data, dict):
        raise ValueError(f"expected JSON object, got {type(data).__name__}")
    keys = (
        "measured_8thread_saturated_tps",
        "measured_8thread_raw_tps",
        "measured_8thread_prof_tps",
        "host_parallel_saturated_tps",
        "wall_core_ms_per_tick",
        "wall_1core_ms_per_tick",
        "wall_8thread_raw_ms_per_tick",
        "overall_speedup_1t_to_8t",
        "live_evolved_ticks_per_second",
        "max_phase_overrun_factor",
        "workload_hashes_match",
        "world_audit_passed",
        "passed",
    )
    return {k: data[k] for k in keys if k in data}


def main() -> int:
    parser = argparse.ArgumentParser(description="Clean AC/Defender-aware verification bench runner")
    parser.add_argument("--exe", default=str(ROOT / "target" / "release" / "verification.exe"))
    parser.add_argument("--mode", choices=("profile-8t", "saturation-bench"), default="profile-8t")
    parser.add_argument(
        "--out",
        help="Output JSON file path (performance.json for saturation-bench, stdout for profile-8t)",
    )
    parser.add_argument("--settle", type=float, default=0.0, help="Initial thermal settle seconds before attempt 1")
    parser.add_argument("--retry-settle", type=float, default=30.0, help="Settle seconds before retry after contention")
    parser.add_argument("--max-wait", type=float, default=180.0, help="Max seconds to wait for MsMpEng to settle per attempt")
    parser.add_argument("--defender-max", type=float, default=5.0, help="Max MsMpEng CPU%% considered uncontended")
    parser.add_argument(
        "--utility-max",
        type=float,
        default=5.0,
        help="Max total %% Processor Utility considered uncontended (0 = disabled; default 5.0)",
    )
    parser.add_argument(
        "--bg-cpu-max",
        type=float,
        default=5.0,
        help="Max concurrent background CPU%% during child run via GetSystemTimes/GetProcessTimes (0 = disabled; default 5.0)",
    )
    parser.add_argument(
        "--min-perf-pct",
        type=float,
        default=0.0,
        help="Min %% Processor Performance required for unthrottled acceptance (0 = disabled)",
    )
    parser.add_argument("--retries", type=int, default=2, help="Retries if POST contention exceeds thresholds")
    parser.add_argument("--no-warm", action="store_true", help="Skip `--help` pre-warm invocation")
    parser.add_argument("--allow-battery", action="store_true", help="Allow running on battery power")
    parser.add_argument("--check-only", action="store_true", help="Print AC/Defender/CPU telemetry and exit")
    args = parser.parse_args()
    for flag, val in (
        ("--settle", args.settle),
        ("--retry-settle", args.retry_settle),
        ("--max-wait", args.max_wait),
        ("--defender-max", args.defender_max),
        ("--utility-max", args.utility_max),
        ("--bg-cpu-max", args.bg_cpu_max),
        ("--min-perf-pct", args.min_perf_pct),
    ):
        if not math.isfinite(val) or val < 0.0:
            parser.error(f"{flag} must be finite and >= 0")
    if args.retries < 0:
        parser.error("--retries must be >= 0")

    allow_battery = args.allow_battery or os.environ.get("GENESIS_ALLOW_BATTERY") == "1"

    if args.check_only:
        ac, def_pct, util_pct, perf_pct, freq_mhz = sample_host_telemetry()
        ac_ok = ac_is_ok(ac, allow_battery)
        def_ok = defender_is_ok(def_pct, args.defender_max)
        util_ok = utility_is_ok(util_pct, args.utility_max)
        idle_perf = perf_is_idle(util_pct)
        perf_ok = perf_is_ok(perf_pct, args.min_perf_pct, util_pct)
        print(
            json.dumps(
                {
                    "ac_line_status": ac,
                    "msmpeng_cpu_pct": def_pct,
                    "processor_utility_pct": util_pct,
                    "processor_perf_pct": perf_pct,
                    "processor_perf_idle": idle_perf,
                    "processor_freq_mhz": freq_mhz,
                    "ready": ac_ok and def_ok and util_ok and perf_ok,
                }
            )
        )
        if ac == 0 and not allow_battery:
            return 3
        if not (ac_ok and def_ok and util_ok and perf_ok):
            return 4
        return 0

    exe = Path(os.path.abspath(args.exe))
    if not exe.is_file():
        print(f"ERROR: executable not found: {exe}", file=sys.stderr)
        return 1
    if not args.out:
        print("ERROR: --out is required unless --check-only is set", file=sys.stderr)
        return 1

    out_path = Path(os.path.abspath(args.out))
    if out_path.is_dir():
        print(f"ERROR: --out path is a directory: {out_path}", file=sys.stderr)
        return 1
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not args.no_warm:
        warm_binary_for_scanner(exe)

    total_attempts = 1 + max(0, args.retries)
    for attempt in range(1, total_attempts + 1):
        settle_s = args.settle if attempt == 1 else args.retry_settle
        pre_ac, pre_def, pre_util, pre_perf, pre_freq, wait_rc = wait_for_quiet_ac(
            min_settle_s=settle_s,
            max_wait_s=max(settle_s, args.max_wait),
            defender_max_pct=args.defender_max,
            utility_max_pct=args.utility_max,
            min_perf_pct=args.min_perf_pct,
            allow_battery=allow_battery,
        )
        pre_perf_tag = " (idle)" if perf_is_idle(pre_util) else ""
        print(
            f"ATTEMPT {attempt}/{total_attempts} PRE: "
            f"ACLineStatus={pre_ac} MsMpEng={pre_def:.2f}% Utility={pre_util:.2f}% "
            f"Perf={pre_perf:.2f}%{pre_perf_tag} Freq={pre_freq:.0f}MHz",
            flush=True,
        )
        if wait_rc == 3:
            print("BATTERY_DETECTED", flush=True)
            return 3
        if wait_rc == 4:
            print("PRE_CONTENDED_TIMEOUT", flush=True)
            return 4

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=f".{out_path.stem}_a{attempt}_",
            dir=str(out_path.parent),
        ) as child_dir:
            tmp_path = Path(child_dir) / "stdout.json"
            win32_ok = _ensure_win32()
            cur_proc = _K32.GetCurrentProcess() if win32_ok else None
            sys0 = read_system_times() if win32_ok else None
            wrap0 = read_process_cpu_100ns(cur_proc) if win32_ok else -1
            sys1 = None
            wrap1 = -1
            child_cpu = -1
            with tmp_path.open("wb") as fh:
                with subprocess.Popen(
                    [str(exe), "--out", str(child_dir), args.mode],
                    cwd=str(ROOT),
                    stdout=fh,
                ) as proc:
                    child_handle = int(proc._handle) if win32_ok and getattr(proc, "_handle", None) is not None else None
                    child_rc = proc.wait()
                    if win32_ok:
                        from ctypes import wintypes

                        sys1 = read_system_times()
                        wrap1 = read_process_cpu_100ns(cur_proc)
                        if child_handle is not None:
                            child_cpu = read_process_cpu_100ns(wintypes.HANDLE(child_handle))
            if not win32_ok:
                bg_cpu_pct = 0.0
            elif sys0 is not None and sys1 is not None and wrap0 >= 0 and wrap1 >= 0 and child_cpu >= 0:
                d_total = (sys1[1] - sys0[1]) + (sys1[2] - sys0[2])
                d_busy = d_total - (sys1[0] - sys0[0])
                d_wrap = max(0, wrap1 - wrap0)
                d_bg = max(0, d_busy - child_cpu - d_wrap)
                bg_cpu_pct = (100.0 * d_bg / d_total) if d_total > 0 else -1.0
            else:
                bg_cpu_pct = -1.0

            child_perf = Path(child_dir) / "performance.json"
            payload_path = (
                child_perf
                if (
                    args.mode == "saturation-bench"
                    and child_perf.is_file()
                    and child_perf.stat().st_size > 0
                )
                else tmp_path
            )
            post_ac, post_windows = sample_post_telemetry_settled(1.0, 1.0)
            win_strs = []
            for wi, w in enumerate(post_windows, 1):
                tag = " (idle)" if perf_is_idle(float(w["util"])) else ""
                win_strs.append(
                    f"W{wi}[+{w['rel_start']:.2f}..{w['rel_end']:.2f}s {w['utc_start']}..{w['utc_end']} "
                    f"Def={w['def']:.2f}% Util={w['util']:.2f}% Perf={w['perf']:.2f}%{tag} Freq={w['freq']:.0f}MHz]"
                )
            if not win_strs:
                win_strs.append("W[unavailable]")
            print(
                f"ATTEMPT {attempt}/{total_attempts} POST: "
                f"rc={child_rc} bytes={payload_path.stat().st_size} "
                f"ACLineStatus={post_ac} BgCPU={bg_cpu_pct:.2f}% {' '.join(win_strs)}",
                flush=True,
            )
            if child_rc != 0:
                return child_rc
            if post_ac == 0 and not allow_battery:
                print("BATTERY_TRANSITION_DURING_RUN", flush=True)
                return 3

            try:
                summary = summarize_json(payload_path)
            except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
                print(f"ERROR: invalid JSON output from {args.mode}: {exc}", file=sys.stderr, flush=True)
                return 1
            print(f"ATTEMPT {attempt}/{total_attempts} SUMMARY: {json.dumps(summary)}", flush=True)

            post_ac_ok = ac_is_ok(post_ac, allow_battery)
            post_bg_ok = bg_cpu_is_ok(bg_cpu_pct, args.bg_cpu_max)
            post_util_limit = args.utility_max
            have_two_windows = len(post_windows) == 2
            post_def_ok = have_two_windows and all(
                defender_is_ok(float(w["def"]), args.defender_max) for w in post_windows
            )
            post_util_ok = have_two_windows and all(
                utility_is_ok(float(w["util"]), post_util_limit) for w in post_windows
            )
            post_perf_ok = have_two_windows and all(
                perf_is_ok(float(w["perf"]), args.min_perf_pct, float(w["util"])) for w in post_windows
            )
            if post_ac_ok and post_bg_ok and post_def_ok and post_util_ok and post_perf_ok:
                payload_path.replace(out_path)
                if args.mode == "saturation-bench" and summary.get("passed") is False:
                    print(f"BENCH_GATE_FAILED: wrote {out_path}", flush=True)
                    return 5
                print(f"CLEAN_OK: wrote {out_path}", flush=True)
                return 0

            reasons = []
            if not post_ac_ok:
                reasons.append(f"ACLineStatus=unknown ({post_ac})")
            if not post_bg_ok:
                if not math.isfinite(bg_cpu_pct) or bg_cpu_pct < 0.0:
                    reasons.append(f"BgCPU=unavailable ({bg_cpu_pct})")
                else:
                    reasons.append(f"BgCPU={bg_cpu_pct:.6g}% > {args.bg_cpu_max:.6g}%")
            if not have_two_windows:
                reasons.append(f"PostWindows={len(post_windows)}/2")
            else:
                if not post_def_ok:
                    post_def_vals = [float(w["def"]) for w in post_windows]
                    if any((not math.isfinite(v) or v < 0.0) for v in post_def_vals):
                        reasons.append(f"MsMpEng=unavailable ({post_def_vals})")
                    else:
                        reasons.append(f"MsMpEng={max(post_def_vals):.6g}% > {args.defender_max:.6g}%")
                if not post_util_ok:
                    post_util_vals = [float(w["util"]) for w in post_windows]
                    if any((not math.isfinite(v) or v < 0.0) for v in post_util_vals):
                        reasons.append(f"Utility=unavailable ({post_util_vals})")
                    else:
                        reasons.append(f"Utility={max(post_util_vals):.6g}% > {post_util_limit:.6g}%")
                if not post_perf_ok:
                    post_perf_vals = [float(w["perf"]) for w in post_windows]
                    if any((not math.isfinite(v) or v < 0.0) for v in post_perf_vals):
                        reasons.append(f"Perf=unavailable ({post_perf_vals})")
                    else:
                        reasons.append(f"Perf={min(post_perf_vals):.6g}% < {args.min_perf_pct:.6g}%")
            contended_path = save_unique_contended(payload_path, out_path, attempt)
            print(
                f"POST_CONTENDED ({'; '.join(reasons)}), saved {contended_path}",
                flush=True,
            )

    print("EXHAUSTED_RETRIES_CONTENDED", flush=True)
    return 4


if __name__ == "__main__":
    raise SystemExit(main())
