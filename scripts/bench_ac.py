#!/usr/bin/env python3
"""AC-power, thermal-settle, and Windows Defender-aware benchmark wrapper.

Prevents two recurring failure modes during Windows saturation profiling:
1. First-run on-execute Windows Defender (MsMpEng) scans contaminating timings
   mid-benchmark (handled by pre-warming the binary with `--help` and waiting
   for MsMpEng CPU% to drop below threshold before starting measurement).
2. Chaining separate manual timer turns for short cooldowns/retries (handled
   inside one bounded runner invocation with structured telemetry).

Exit codes:
  0 - Clean benchmark completed (AC online, pre/post MsMpEng <= threshold)
  1 - Benchmark execution failed or invalid arguments
  3 - Battery power detected (ACLineStatus == 0)
  4 - Host stayed contended after exhausting retries / max-wait timeout
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def get_ac_line_status() -> int:
    """Return Windows ACLineStatus (0=battery, 1=AC, 255=unknown). 1 on non-Windows."""
    if os.name != "nt":
        return 1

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


def sample_host_telemetry() -> tuple[int, float, float]:
    """Sample (ac_line_status, msmpeng_cpu_pct, total_cpu_utility_pct) locale-safely."""
    ac = get_ac_line_status()
    if os.name != "nt":
        return ac, 0.0, 0.0

    ps = (
        "$inv = [System.Globalization.CultureInfo]::InvariantCulture; "
        "$u = 0.0; "
        "try { $cs = (Get-Counter '\\Processor Information(_Total)\\% Processor Utility' "
        "-SampleInterval 1 -MaxSamples 1 -ErrorAction Stop).CounterSamples; "
        "if ($cs.Count -gt 0) { $u = [double]$cs[0].CookedValue } } catch {}; "
        "$d = 0.0; "
        "try { $ds = (Get-Counter '\\Process(MsMpEng*)\\% Processor Time' "
        "-SampleInterval 1 -MaxSamples 1 -ErrorAction Stop).CounterSamples; "
        "foreach ($x in $ds) { $d += [double]$x.CookedValue } } catch {}; "
        "Write-Output ([string]::Format($inv, '{0:F2} {1:F2}', $d, $u))"
    )
    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", ps],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=15,
        ).strip()
        parts = out.splitlines()[-1].split()
        return ac, float(parts[0]), float(parts[1])
    except Exception:
        return ac, -1.0, -1.0


def wait_for_quiet_ac(
    *,
    min_settle_s: float,
    max_wait_s: float,
    defender_max_pct: float,
    allow_battery: bool,
    quiet_streak_needed: int = 2,
) -> tuple[int, float, float, int]:
    """Wait until min_settle_s elapses AND MsMpEng stays <= defender_max_pct."""
    start = time.monotonic()
    deadline = start + max(min_settle_s, max_wait_s)
    streak = 0
    while True:
        ac, def_pct, util_pct = sample_host_telemetry()
        elapsed = time.monotonic() - start
        if ac == 0 and not allow_battery:
            return ac, def_pct, util_pct, 3
        defender_ok = (def_pct >= 0.0 and def_pct <= defender_max_pct) or def_pct < 0.0
        if defender_ok:
            streak += 1
        else:
            streak = 0
        if elapsed >= min_settle_s and streak >= quiet_streak_needed:
            return ac, def_pct, util_pct, 0
        if time.monotonic() >= deadline:
            return ac, def_pct, util_pct, 4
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


def summarize_json(path: Path) -> dict[str, object]:
    data = json.loads(path.read_text(encoding="utf-8"))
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
    parser.add_argument("--out", help="Output JSON file path for verification stdout")
    parser.add_argument("--settle", type=float, default=0.0, help="Initial thermal settle seconds before attempt 1")
    parser.add_argument("--retry-settle", type=float, default=30.0, help="Settle seconds before retry after contention")
    parser.add_argument("--max-wait", type=float, default=180.0, help="Max seconds to wait for MsMpEng to settle per attempt")
    parser.add_argument("--defender-max", type=float, default=5.0, help="Max MsMpEng CPU%% considered uncontended")
    parser.add_argument("--retries", type=int, default=2, help="Retries if POST MsMpEng exceeds --defender-max")
    parser.add_argument("--no-warm", action="store_true", help="Skip `--help` pre-warm invocation")
    parser.add_argument("--allow-battery", action="store_true", help="Allow running on battery power")
    parser.add_argument("--check-only", action="store_true", help="Print AC/Defender/CPU telemetry and exit")
    args = parser.parse_args()

    allow_battery = args.allow_battery or os.environ.get("GENESIS_ALLOW_BATTERY") == "1"

    if args.check_only:
        ac, def_pct, util_pct = sample_host_telemetry()
        print(
            json.dumps(
                {
                    "ac_line_status": ac,
                    "msmpeng_cpu_pct": def_pct,
                    "processor_utility_pct": util_pct,
                    "ready": (ac != 0 or allow_battery) and (def_pct <= args.defender_max),
                }
            )
        )
        if ac == 0 and not allow_battery:
            return 3
        if def_pct > args.defender_max:
            return 4
        return 0

    exe = Path(args.exe)
    if not exe.is_file():
        print(f"ERROR: executable not found: {exe}", file=sys.stderr)
        return 1
    if not args.out:
        print("ERROR: --out is required unless --check-only is set", file=sys.stderr)
        return 1

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not args.no_warm:
        warm_binary_for_scanner(exe)

    total_attempts = 1 + max(0, args.retries)
    for attempt in range(1, total_attempts + 1):
        settle_s = args.settle if attempt == 1 else args.retry_settle
        pre_ac, pre_def, pre_util, wait_rc = wait_for_quiet_ac(
            min_settle_s=settle_s,
            max_wait_s=max(settle_s, args.max_wait),
            defender_max_pct=args.defender_max,
            allow_battery=allow_battery,
        )
        print(
            f"ATTEMPT {attempt}/{total_attempts} PRE: "
            f"ACLineStatus={pre_ac} MsMpEng={pre_def:.2f}% Utility={pre_util:.2f}%",
            flush=True,
        )
        if wait_rc == 3:
            print("BATTERY_DETECTED", flush=True)
            return 3
        if wait_rc == 4:
            print("PRE_CONTENDED_TIMEOUT", flush=True)
            return 4

        tmp_path = out_path.with_suffix(out_path.suffix + f".attempt{attempt}.tmp")
        with tmp_path.open("wb") as fh:
            proc = subprocess.run([str(exe), args.mode], cwd=str(ROOT), stdout=fh)
        post_ac, post_def, post_util = sample_host_telemetry()
        print(
            f"ATTEMPT {attempt}/{total_attempts} POST: "
            f"rc={proc.returncode} bytes={tmp_path.stat().st_size} "
            f"ACLineStatus={post_ac} MsMpEng={post_def:.2f}% Utility={post_util:.2f}%",
            flush=True,
        )
        if proc.returncode != 0:
            return proc.returncode
        if post_ac == 0 and not allow_battery:
            print("BATTERY_TRANSITION_DURING_RUN", flush=True)
            return 3

        summary = summarize_json(tmp_path)
        print(f"ATTEMPT {attempt}/{total_attempts} SUMMARY: {json.dumps(summary)}", flush=True)

        if post_def <= args.defender_max:
            tmp_path.replace(out_path)
            print(f"CLEAN_OK: wrote {out_path}", flush=True)
            return 0

        contended_path = out_path.with_name(f"{out_path.stem}_contended_{attempt}{out_path.suffix}")
        tmp_path.replace(contended_path)
        print(
            f"POST_CONTENDED (MsMpEng={post_def:.2f}% > {args.defender_max:.2f}%), "
            f"saved {contended_path}",
            flush=True,
        )

    print("EXHAUSTED_RETRIES_CONTENDED", flush=True)
    return 4


if __name__ == "__main__":
    raise SystemExit(main())
