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
  4 - Host stayed contended or AC/Defender/Utility telemetry unavailable after retries / timeout
  5 - Clean host telemetry, but saturation-bench reported passed=false
"""
from __future__ import annotations

import argparse
import ctypes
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


def sample_host_telemetry() -> tuple[int, float, float, float, float]:
    """Sample `(ac_line_status, msmpeng_cpu_pct, total_cpu_utility_pct, proc_perf_pct, proc_freq_mhz)` locale-safely.

    On non-Windows hosts, returns `(255, 0.0, -1.0, -1.0, -1.0)` because AC status is unmeasured
    (`--allow-battery` governs acceptance), Defender is absent, and Windows performance counters
    are unavailable.
    """
    ac = get_ac_line_status()
    if os.name != "nt":
        return ac, 0.0, -1.0, -1.0, -1.0

    ps = (
        "$inv = [System.Globalization.CultureInfo]::InvariantCulture; "
        "$u = -1.0; $p = -1.0; $f = -1.0; "
        "try { $cs = (Get-Counter -Counter @("
        "'\\Processor Information(_Total)\\% Processor Utility',"
        "'\\Processor Information(_Total)\\% Processor Performance',"
        "'\\Processor Information(_Total)\\Processor Frequency') "
        "-SampleInterval 1 -MaxSamples 1 -ErrorAction Stop).CounterSamples; "
        "if ($null -ne $cs) { foreach ($c in $cs) { "
        "if ($null -eq $c -or $null -eq $c.Status -or $c.Status -ne 0 -or $null -eq $c.CookedValue) { continue }; "
        "$v = [double]$c.CookedValue; "
        "if ([double]::IsNaN($v) -or [double]::IsInfinity($v) -or $v -lt 0.0) { continue }; "
        "$path = [string]$c.Path; "
        "if ($path.EndsWith('% processor utility')) { $u = $v } "
        "elseif ($path.EndsWith('% processor performance')) { $p = $v } "
        "elseif ($path.EndsWith('processor frequency')) { $f = $v } } } } catch {}; "
        "$d = -1.0; "
        "try { $ds = (Get-Counter '\\Process(MsMpEng*)\\% Processor Time' "
        "-SampleInterval 1 -MaxSamples 1 -ErrorAction Stop).CounterSamples; "
        "if ($null -ne $ds -and $ds.Count -gt 0) { $sum = 0.0; $ok = $true; "
        "foreach ($x in $ds) { "
        "if ($null -eq $x -or $null -eq $x.Status -or $x.Status -ne 0 -or $null -eq $x.CookedValue) { $ok = $false; break }; "
        "$v = [double]$x.CookedValue; "
        "if ([double]::IsNaN($v) -or [double]::IsInfinity($v) -or $v -lt 0.0) { $ok = $false; break }; "
        "$sum += $v }; "
        "if ($ok -and -not [double]::IsNaN($sum) -and -not [double]::IsInfinity($sum)) { $d = $sum } } } catch {}; "
        "Write-Output ([string]::Format($inv, '{0:G17} {1:G17} {2:G17} {3:G17}', $d, $u, $p, $f))"
    )
    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", ps],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=15,
        ).strip()
        lines = out.splitlines()
        if not lines:
            return ac, -1.0, -1.0, -1.0, -1.0
        parts = lines[-1].split()
        if len(parts) != 4:
            return ac, -1.0, -1.0, -1.0, -1.0
        d = float(parts[0])
        u = float(parts[1])
        p = float(parts[2])
        f = float(parts[3])
        if not math.isfinite(d) or d < 0.0:
            d = -1.0
        if not math.isfinite(u) or u < 0.0:
            u = -1.0
        if not math.isfinite(p) or p < 0.0:
            p = -1.0
        if not math.isfinite(f) or f < 0.0:
            f = -1.0
        return ac, d, u, p, f
    except Exception:
        return ac, -1.0, -1.0, -1.0, -1.0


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
            with tmp_path.open("wb") as fh:
                proc = subprocess.run(
                    [str(exe), "--out", str(child_dir), args.mode],
                    cwd=str(ROOT),
                    stdout=fh,
                )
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
            post_ac, post_def, post_util, post_perf, post_freq = sample_host_telemetry()
            post_perf_tag = " (idle)" if perf_is_idle(post_util) else ""
            print(
                f"ATTEMPT {attempt}/{total_attempts} POST: "
                f"rc={proc.returncode} bytes={payload_path.stat().st_size} "
                f"ACLineStatus={post_ac} MsMpEng={post_def:.2f}% Utility={post_util:.2f}% "
                f"Perf={post_perf:.2f}%{post_perf_tag} Freq={post_freq:.0f}MHz",
                flush=True,
            )
            if proc.returncode != 0:
                return proc.returncode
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
            post_def_ok = defender_is_ok(post_def, args.defender_max)
            post_util_limit = args.utility_max
            post_util_ok = utility_is_ok(post_util, post_util_limit)
            post_perf_ok = perf_is_ok(post_perf, args.min_perf_pct, post_util)
            if post_ac_ok and post_def_ok and post_util_ok and post_perf_ok:
                payload_path.replace(out_path)
                if args.mode == "saturation-bench" and summary.get("passed") is False:
                    print(f"BENCH_GATE_FAILED: wrote {out_path}", flush=True)
                    return 5
                print(f"CLEAN_OK: wrote {out_path}", flush=True)
                return 0

            reasons = []
            if not post_ac_ok:
                reasons.append(f"ACLineStatus=unknown ({post_ac})")
            if not post_def_ok:
                if not math.isfinite(post_def) or post_def < 0.0:
                    reasons.append(f"MsMpEng=unavailable ({post_def})")
                else:
                    reasons.append(f"MsMpEng={post_def:.6g}% > {args.defender_max:.6g}%")
            if not post_util_ok:
                if not math.isfinite(post_util) or post_util < 0.0:
                    reasons.append(f"Utility=unavailable ({post_util})")
                else:
                    reasons.append(f"Utility={post_util:.6g}% > {post_util_limit:.6g}%")
            if not post_perf_ok:
                if not math.isfinite(post_perf) or post_perf < 0.0:
                    reasons.append(f"Perf=unavailable ({post_perf})")
                else:
                    reasons.append(f"Perf={post_perf:.6g}% < {args.min_perf_pct:.6g}%")
            contended_path = save_unique_contended(payload_path, out_path, attempt)
            print(
                f"POST_CONTENDED ({'; '.join(reasons)}), saved {contended_path}",
                flush=True,
            )

    print("EXHAUSTED_RETRIES_CONTENDED", flush=True)
    return 4


if __name__ == "__main__":
    raise SystemExit(main())
