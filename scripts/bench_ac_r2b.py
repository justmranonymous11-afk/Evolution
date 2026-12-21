#!/usr/bin/env python3
"""AC-power, thermal-settle, and Defender-aware wrapper for `saturation-bench-r2b`.

Reuses all win32 telemetry, PDH sampling, JSON summary validation, and clean-host gating
directly from `scripts/bench_ac.py` without modifying any frozen file.
"""
from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import bench_ac


def _req_bool(obj: dict[str, object], key: str, ctx: str) -> bool:
    if key not in obj or type(obj[key]) is not bool:
        raise ValueError(f"{ctx}.{key} must be bool, got {obj.get(key)!r}")
    return bool(obj[key])


U64_MAX = (1 << 64) - 1


def _req_nonneg_int(obj: dict[str, object], key: str, ctx: str) -> int:
    val = obj.get(key)
    if key not in obj or type(val) is not int or val < 0 or val > U64_MAX:
        raise ValueError(f"{ctx}.{key} must be u64 in [0, {U64_MAX}], got {val!r}")
    return int(val)


def _req_finite_float(
    obj: dict[str, object],
    key: str,
    ctx: str,
    *,
    ge: float | None = None,
    gt: float | None = None,
) -> float:
    val = obj.get(key)
    if key not in obj or isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{ctx}.{key} must be number, got {val!r}")
    try:
        f = float(val)
    except OverflowError as exc:
        raise ValueError(f"{ctx}.{key} overflows IEEE-754 float: {exc}") from exc
    if not math.isfinite(f):
        raise ValueError(f"{ctx}.{key} must be finite, got {val!r}")
    if ge is not None and f < ge:
        raise ValueError(f"{ctx}.{key} must be >= {ge}, got {f}")
    if gt is not None and f <= gt:
        raise ValueError(f"{ctx}.{key} must be > {gt}, got {f}")
    return f


_EXPECTED_R2B_BOOL_FLAGS = (
    "enable_intralocus_recomb",
    "p1_interface_mix",
    "p3_mass_action_bed",
    "use_swept_contact_predation",
    "use_non_interpenetrating_birth",
    "use_age_expenditure_senescence",
    "use_stock_dependent_sediment",
    "use_unified_feeding_kernel",
    "use_energetic_germination",
    "disable_optical_relief",
    "use_projected_area_optical",
    "enable_f2_same_layer_par",
    "use_prepaid_stroke_escrow",
    "use_settled_interoception",
    "disable_sh_linear_slip",
    "use_physical_modal_admission",
    "disable_fixed_rollout_candidates",
    "use_funded_target_slew",
)


def summarize_r2b_json(payload_path: Path, raw_bytes: bytes | None = None) -> dict[str, object]:
    data = payload_path.read_bytes() if raw_bytes is None else raw_bytes
    raw_obj = json.loads(data.decode("utf-8"), parse_constant=bench_ac._reject_json_constant)
    if not isinstance(raw_obj, dict):
        raise ValueError("R2B payload must be a JSON object")

    if _req_bool(raw_obj, "r2b_enabled_mode", "payload") is not True:
        raise ValueError("payload.r2b_enabled_mode must be True for saturation-bench-r2b")
    raw_passed = _req_bool(raw_obj, "passed", "payload")
    raw_cpu_pass = _req_bool(raw_obj, "cpu_budget_pass", "payload")
    raw_tps_pass = _req_bool(raw_obj, "measured_8thread_tps_pass", "payload")
    xpbd_core_ms = _req_finite_float(raw_obj, "xpbd_core_ms", "payload", gt=0.0)
    xpbd_r2b_pass = _req_bool(raw_obj, "xpbd_r2b_pass", "payload")

    phases = raw_obj.get("phases")
    if not isinstance(phases, list):
        raise ValueError("payload.phases must be a list")
    xpbd_phases = [p for p in phases if isinstance(p, dict) and p.get("phase") == "xpbd"]
    if len(xpbd_phases) != 1:
        raise ValueError(f"expected single xpbd phase in payload, got {len(xpbd_phases)}")
    xpbd_phase_ms = _req_finite_float(xpbd_phases[0], "measured_core_ms_per_tick", "phases[xpbd]", gt=0.0)
    if abs(xpbd_core_ms - xpbd_phase_ms) > 1e-9:
        raise ValueError(f"xpbd_core_ms={xpbd_core_ms} != phases[xpbd]={xpbd_phase_ms}")

    eff_flags = raw_obj.get("effective_flags")
    if not isinstance(eff_flags, dict):
        raise ValueError("missing or non-object effective_flags")
    for flag_name in _EXPECTED_R2B_BOOL_FLAGS:
        if _req_bool(eff_flags, flag_name, "effective_flags") is not True:
            raise ValueError(
                f"effective_flags.{flag_name} must be literal True for saturation-bench-r2b"
            )
    p2_eps = _req_finite_float(eff_flags, "p2_spatial_eps", "effective_flags", gt=0.0)
    if abs(p2_eps - 0.15) > 1e-12:
        raise ValueError(f"effective_flags.p2_spatial_eps expected 0.15, got {p2_eps}")

    diag = raw_obj.get("r2b_work_diagnostics")
    if not isinstance(diag, dict):
        raise ValueError("missing or non-object r2b_work_diagnostics")
    work_closure_ok = _req_bool(diag, "work_closure_ok", "r2b_work_diagnostics")
    diag_hash_ok = _req_bool(diag, "diag_hash_matches_timed", "r2b_work_diagnostics")
    work_audit_active = _req_bool(diag, "work_audit_active", "r2b_work_diagnostics")
    if work_audit_active is not True:
        raise ValueError("r2b_work_diagnostics.work_audit_active must be literal True")
    violations = _req_nonneg_int(diag, "work_closure_violations", "r2b_work_diagnostics")
    unaudited = _req_nonneg_int(diag, "work_unaudited_ticks", "r2b_work_diagnostics")
    nonfinite = _req_nonneg_int(diag, "work_nonfinite_ticks", "r2b_work_diagnostics")
    zero_budget = _req_nonneg_int(diag, "work_zero_budget_ticks", "r2b_work_diagnostics")
    audited_ticks = _req_nonneg_int(diag, "work_audited_ticks", "r2b_work_diagnostics")
    funded_ticks = _req_nonneg_int(diag, "work_funded_ticks", "r2b_work_diagnostics")
    fresh_paid = _req_nonneg_int(diag, "work_fresh_paid_ticks", "r2b_work_diagnostics")
    fresh_paid_uj = _req_nonneg_int(diag, "work_fresh_paid_uj", "r2b_work_diagnostics")
    escrow_only = _req_nonneg_int(diag, "work_escrow_only_ticks", "r2b_work_diagnostics")
    post_warmup_free = _req_nonneg_int(raw_obj, "post_warmup_free_organisms", "payload")
    funded_audited = _req_nonneg_int(diag, "work_funded_audited_ticks", "r2b_work_diagnostics")
    peel_only = _req_nonneg_int(diag, "work_peel_only_ticks", "r2b_work_diagnostics")
    quad_hits = _req_nonneg_int(diag, "timed_audited_quad_hits", "r2b_work_diagnostics")
    quad_budget_fb = _req_nonneg_int(diag, "timed_audited_quad_budget_fallbacks", "r2b_work_diagnostics")
    quad_other_fb = _req_nonneg_int(diag, "timed_audited_quad_other_fallbacks", "r2b_work_diagnostics")
    leg_oct_hits = _req_nonneg_int(diag, "timed_audited_leg_oct_hits", "r2b_work_diagnostics")
    leg_budget_fb = _req_nonneg_int(diag, "timed_audited_leg_oct_budget_fallbacks", "r2b_work_diagnostics")
    leg_other_fb = _req_nonneg_int(diag, "timed_audited_leg_oct_other_fallbacks", "r2b_work_diagnostics")
    all_quad_hits = _req_nonneg_int(diag, "audited_quad_hits", "r2b_work_diagnostics")
    all_quad_budget_fb = _req_nonneg_int(diag, "audited_quad_budget_fallbacks", "r2b_work_diagnostics")
    all_quad_other_fb = _req_nonneg_int(diag, "audited_quad_other_fallbacks", "r2b_work_diagnostics")
    all_leg_hits = _req_nonneg_int(diag, "audited_leg_oct_hits", "r2b_work_diagnostics")
    all_leg_budget_fb = _req_nonneg_int(diag, "audited_leg_oct_budget_fallbacks", "r2b_work_diagnostics")
    all_leg_other_fb = _req_nonneg_int(diag, "audited_leg_oct_other_fallbacks", "r2b_work_diagnostics")
    org_bytes = _req_nonneg_int(diag, "size_of_organism_bytes", "r2b_work_diagnostics")
    if org_bytes <= 0:
        raise ValueError(f"r2b_work_diagnostics.size_of_organism_bytes must be > 0, got {org_bytes}")
    max_excess_j = _req_finite_float(diag, "work_max_excess_j", "r2b_work_diagnostics", ge=0.0)
    work_pos_j_sum = _req_finite_float(diag, "work_pos_j_sum", "r2b_work_diagnostics", ge=0.0)
    work_debited_j_sum = _req_finite_float(diag, "work_debited_j_sum", "r2b_work_diagnostics", ge=0.0)

    if fresh_paid + escrow_only != funded_ticks:
        raise ValueError(
            f"inconsistent work_fresh_paid_ticks ({fresh_paid}) + "
            f"work_escrow_only_ticks ({escrow_only}) != work_funded_ticks ({funded_ticks})"
        )
    if (fresh_paid == 0 and fresh_paid_uj != 0) or (fresh_paid > 0 and fresh_paid_uj < fresh_paid):
        raise ValueError(
            f"inconsistent work_fresh_paid_ticks={fresh_paid} vs work_fresh_paid_uj={fresh_paid_uj}"
        )
    if funded_audited > audited_ticks:
        raise ValueError(
            f"inconsistent work_funded_audited_ticks ({funded_audited}) > work_audited_ticks ({audited_ticks})"
        )
    if funded_audited > funded_ticks or peel_only > funded_ticks:
        raise ValueError(
            f"inconsistent funded split funded_audited={funded_audited}, peel_only={peel_only} > funded={funded_ticks}"
        )
    if funded_audited == 0 and work_debited_j_sum > 0.0:
        raise ValueError(
            f"contradictory zero work_funded_audited_ticks with positive work_debited_j_sum={work_debited_j_sum}"
        )
    prepaid_escrow_max_uj = 1.0 - 1e-12
    max_escrow_holders = min(funded_audited, post_warmup_free)
    avail_uj = float(fresh_paid_uj) + float(max_escrow_holders) * prepaid_escrow_max_uj
    fp_guard = 1.0 + (float(funded_audited) + 1.0) * (sys.float_info.epsilon * 0.5)
    max_debited_j = avail_uj * 1.0e-6 * fp_guard
    if not math.isfinite(max_debited_j) or work_debited_j_sum > max_debited_j:
        raise ValueError(
            f"impossible work_debited_j_sum={work_debited_j_sum!r} > available funding upper bound "
            f"{max_debited_j!r} (fresh_paid_uj={fresh_paid_uj}, escrow_holders={max_escrow_holders})"
        )
    if nonfinite == 0 and unaudited == 0:
        if max_excess_j == 0.0:
            if work_pos_j_sum > work_debited_j_sum:
                raise ValueError(
                    f"contradictory zero-excess work_pos_j_sum={work_pos_j_sum!r} > "
                    f"work_debited_j_sum={work_debited_j_sum!r}"
                )
        else:
            max_possible_pos_j = (work_debited_j_sum + float(audited_ticks) * max_excess_j) * (1.0 + 1e-9)
            if work_pos_j_sum > max_possible_pos_j:
                raise ValueError(
                    f"contradictory work_pos_j_sum={work_pos_j_sum} exceeds budget+excess upper bound "
                    f"{max_possible_pos_j} (debited={work_debited_j_sum}, max_excess={max_excess_j}, "
                    f"audited_ticks={audited_ticks})"
                )
            if work_pos_j_sum + 1e-12 < max_excess_j * (1.0 - 1e-9):
                raise ValueError(
                    f"contradictory work_max_excess_j={max_excess_j} exceeds total work_pos_j_sum={work_pos_j_sum}"
                )
    if zero_budget > audited_ticks or nonfinite > audited_ticks:
        raise ValueError(
            f"inconsistent zero_budget ({zero_budget}) or nonfinite ({nonfinite}) > work_audited_ticks ({audited_ticks})"
        )
    leg_fb_total = all_leg_budget_fb + all_leg_other_fb
    if all_leg_hits == 0 and (leg_fb_total % 8) != 0:
        raise ValueError(
            f"impossible audited_leg_oct_hits=0 with non-multiple-of-8 legged fallbacks ({leg_fb_total})"
        )
    hf = all_leg_hits + leg_fb_total
    min_oct_batches = max(all_leg_hits, (hf + 7) // 8)
    min_simd_lanes = (
        4 * (all_quad_hits + all_quad_budget_fb + all_quad_other_fb)
        + 8 * min_oct_batches
    )
    if min_simd_lanes > U64_MAX or audited_ticks + unaudited < min_simd_lanes:
        raise ValueError(
            f"impossible audited+unaudited ({audited_ticks + unaudited}) < min_simd_lanes ({min_simd_lanes})"
        )
    if all_leg_budget_fb > funded_audited + unaudited:
        raise ValueError(
            f"impossible audited_leg_oct_budget_fallbacks ({all_leg_budget_fb}) > "
            f"funded_audited+unaudited ({funded_audited + unaudited})"
        )
    simd_match_ok = (
        quad_hits == all_quad_hits
        and quad_budget_fb == all_quad_budget_fb
        and quad_other_fb == all_quad_other_fb
        and leg_oct_hits == all_leg_hits
        and leg_budget_fb == all_leg_budget_fb
        and leg_other_fb == all_leg_other_fb
    )
    if diag_hash_ok and not simd_match_ok:
        raise ValueError(
            "inconsistent timed vs diagnostic audited SIMD counters despite diag_hash_matches_timed=True"
        )

    work_agg_ok = (
        work_pos_j_sum <= work_debited_j_sum
        and work_debited_j_sum <= max_debited_j
        and (funded_audited > 0 or (work_debited_j_sum == 0.0 and work_pos_j_sum == 0.0))
    )
    work_upper_ok = (
        diag_hash_ok
        and simd_match_ok
        and (all_leg_hits > 0 or (leg_fb_total % 8) == 0)
        and audited_ticks >= min_simd_lanes
        and all_leg_budget_fb <= funded_audited
        and violations == 0
        and unaudited == 0
        and nonfinite == 0
        and zero_budget == 0
        and max_excess_j == 0.0
        and (funded_audited + peel_only == funded_ticks)
        and funded_audited <= audited_ticks
        and work_agg_ok
        and audited_ticks > 0
    )
    if work_closure_ok is not work_upper_ok:
        raise ValueError(
            f"inconsistent r2b_work_diagnostics.work_closure_ok={work_closure_ok!r} "
            f"vs expected {work_upper_ok!r}"
        )

    ctrl_obj = dict(raw_obj)
    ctrl_obj["passed"] = raw_cpu_pass and raw_tps_pass
    fd, tmp_name = tempfile.mkstemp(prefix="_ctrl_check_", suffix=".json", dir=str(payload_path.parent))
    ctrl_path = Path(tmp_name)
    try:
        os.close(fd)
        ctrl_path.write_text(json.dumps(ctrl_obj), encoding="utf-8")
        summary = bench_ac.summarize_json(ctrl_path, "saturation-bench")
    finally:
        ctrl_path.unlink(missing_ok=True)

    ctrl_passed = _req_bool(summary, "passed", "ctrl_summary")
    exp_raw_passed = ctrl_passed and work_closure_ok
    if raw_passed is not exp_raw_passed:
        raise ValueError(
            f"inconsistent R2B passed={raw_passed!r} vs expected {exp_raw_passed!r} "
            f"(ctrl_passed={ctrl_passed!r}, work_closure_ok={work_closure_ok!r})"
        )

    meas_8t = _req_finite_float(raw_obj, "measured_8thread_saturated_tps", "payload", gt=0.0)
    meas_tot = _req_finite_float(raw_obj, "measured_total_core_ms_per_tick", "payload", gt=0.0)
    exp_xpbd_r2b = (
        ctrl_passed
        and meas_8t >= 400.0
        and xpbd_core_ms <= 10.12
        and meas_tot <= bench_ac.FROZEN_TOTAL_BUDGET_MS
        and work_closure_ok
        and quad_hits > 0
        and leg_oct_hits > 0
    )
    if xpbd_r2b_pass is not exp_xpbd_r2b:
        raise ValueError(
            f"inconsistent xpbd_r2b_pass={xpbd_r2b_pass!r} vs expected {exp_xpbd_r2b!r}"
        )

    summary["passed"] = raw_passed
    summary["payload_sha256"] = hashlib.sha256(data).hexdigest()
    summary["xpbd_core_ms"] = xpbd_core_ms
    summary["xpbd_r2b_pass"] = xpbd_r2b_pass
    summary["r2b_work_diagnostics"] = diag
    return summary


def _save_unique_contended_bytes(payload_raw: bytes, out_path: Path, attempt: int) -> Path:
    pid = os.getpid()
    for seq in itertools.count():
        contended_path = out_path.with_name(
            f"{out_path.stem}_contended_{attempt}_{pid}_{seq}{out_path.suffix}"
        )
        try:
            fh = contended_path.open("xb")
        except FileExistsError:
            continue
        written = False
        try:
            with fh:
                fh.write(payload_raw)
            written = True
            return contended_path
        finally:
            if not written:
                contended_path.unlink(missing_ok=True)


def _promote_bytes_inherited_acl(payload_raw: bytes, out_path: Path) -> None:
    pid = os.getpid()
    for seq in itertools.count():
        tmp_promote = out_path.with_name(
            f".{out_path.name}.promote.{pid}.{seq}.tmp"
        )
        try:
            fh = tmp_promote.open("xb")
        except FileExistsError:
            continue
        replaced = False
        try:
            with fh:
                fh.write(payload_raw)
            os.replace(tmp_promote, out_path)
            replaced = True
            return
        finally:
            if not replaced:
                tmp_promote.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Clean AC/Defender-aware R2B enabled benchmark runner")
    parser.add_argument("--exe", default=str(bench_ac.ROOT / "target" / "release" / "verification.exe"))
    parser.add_argument("--out", required=True, help="Output JSON file path for R2B performance.json")
    parser.add_argument("--settle", type=float, default=0.0, help="Initial thermal settle seconds before attempt 1")
    parser.add_argument("--retry-settle", type=float, default=30.0, help="Settle seconds before retry after contention")
    parser.add_argument("--max-wait", type=float, default=180.0, help="Max seconds to wait for MsMpEng to settle per attempt")
    parser.add_argument("--defender-max", type=float, default=5.0, help="Max MsMpEng CPU%% considered uncontended")
    parser.add_argument("--utility-max", type=float, default=5.0, help="Max total %% Processor Utility considered uncontended")
    parser.add_argument("--bg-cpu-max", type=float, default=5.0, help="Max concurrent background CPU%% during child run")
    parser.add_argument("--min-perf-pct", type=float, default=80.0, help="Min %% Processor Performance required")
    parser.add_argument("--retries", type=int, default=2, help="Retries if POST contention exceeds thresholds")
    parser.add_argument("--no-warm", action="store_true", help="Skip `--help` pre-warm invocation")
    parser.add_argument("--allow-battery", action="store_true", help="Allow running on battery power")
    args = parser.parse_args()

    allow_battery = args.allow_battery or os.environ.get("GENESIS_ALLOW_BATTERY") == "1"
    exe = Path(os.path.abspath(args.exe))
    if not exe.is_file():
        print(f"ERROR: executable not found: {exe}", file=sys.stderr)
        return 1
    out_path = Path(os.path.abspath(args.out))
    if out_path.is_dir():
        print(f"ERROR: --out path is a directory: {out_path}", file=sys.stderr)
        return 1
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not args.no_warm:
        bench_ac.warm_binary_for_scanner(exe)

    total_attempts = 1 + max(0, args.retries)
    attempts_log: list[dict[str, object]] = []
    telemetry_base: dict[str, object] = {
        "exe": str(exe),
        "exe_sha256": bench_ac.sha256_file(exe),
        "out": str(out_path),
        "args": {
            "mode": "saturation-bench-r2b",
            "settle": args.settle,
            "retry_settle": args.retry_settle,
            "max_wait": args.max_wait,
            "defender_max": args.defender_max,
            "utility_max": args.utility_max,
            "bg_cpu_max": args.bg_cpu_max,
            "min_perf_pct": args.min_perf_pct,
            "retries": args.retries,
            "no_warm": args.no_warm,
            "allow_battery": allow_battery,
        },
        "attempts": attempts_log,
    }

    for attempt in range(1, total_attempts + 1):
        settle_s = args.settle if attempt == 1 else args.retry_settle
        pre_ac, pre_def, pre_util, pre_perf, pre_freq, wait_rc = bench_ac.wait_for_quiet_ac(
            min_settle_s=settle_s,
            max_wait_s=max(settle_s, args.max_wait),
            defender_max_pct=args.defender_max,
            utility_max_pct=args.utility_max,
            min_perf_pct=args.min_perf_pct,
            allow_battery=allow_battery,
        )
        attempt_rec: dict[str, object] = {
            "attempt": attempt,
            "utc_start": bench_ac._utc_iso(),
            "pre": {
                "ac_line_status": pre_ac,
                "msmpeng_cpu_pct": pre_def,
                "processor_utility_pct": pre_util,
                "processor_perf_pct": pre_perf,
                "processor_freq_mhz": pre_freq,
                "wait_rc": wait_rc,
            },
        }
        attempts_log.append(attempt_rec)
        print(
            f"ATTEMPT {attempt}/{total_attempts} PRE: "
            f"ACLineStatus={pre_ac} MsMpEng={pre_def:.2f}% Utility={pre_util:.2f}% "
            f"Perf={pre_perf:.2f}% Freq={pre_freq:.0f}MHz",
            flush=True,
        )
        if wait_rc == 3:
            bench_ac.write_telemetry_sidecar(out_path, {**telemetry_base, "final_verdict": "BATTERY_DETECTED", "exit_code": 3})
            return 3
        if wait_rc == 4:
            bench_ac.write_telemetry_sidecar(out_path, {**telemetry_base, "final_verdict": "PRE_CONTENDED_TIMEOUT", "exit_code": 4})
            return 4

        with tempfile.TemporaryDirectory(prefix=f".{out_path.stem}_a{attempt}_", dir=str(out_path.parent)) as child_dir:
            tmp_path = Path(child_dir) / "stdout.json"
            win32_ok = bench_ac._ensure_win32()
            cur_proc = bench_ac._K32.GetCurrentProcess() if win32_ok else None
            sys0 = bench_ac.read_system_times() if win32_ok else None
            wrap0 = bench_ac.read_process_cpu_100ns(cur_proc) if win32_ok else -1
            child_cpu = -1
            in_run_perf_samples: list[float] = []
            in_run_def_samples: list[float] = []
            in_run_util_samples: list[float] = []
            with tmp_path.open("wb") as fh:
                with subprocess.Popen(
                    [str(exe), "--out", str(child_dir), "saturation-bench-r2b"],
                    cwd=str(bench_ac.ROOT),
                    stdout=fh,
                ) as proc:
                    child_handle = int(proc._handle) if win32_ok and getattr(proc, "_handle", None) is not None else None
                    in_run_sess = None
                    if win32_ok:
                        try:
                            in_run_sess = bench_ac._PdhSession()
                            if not in_run_sess.collect():
                                in_run_sess.close()
                                in_run_sess = None
                        except Exception:
                            in_run_sess = None

                    def _sample_in_run() -> None:
                        if in_run_sess is None:
                            return
                        try:
                            if in_run_sess.collect():
                                d_in, u_in, p_in, _f = in_run_sess.read_values()
                                if math.isfinite(d_in) and d_in >= 0.0:
                                    in_run_def_samples.append(float(d_in))
                                if math.isfinite(u_in) and u_in >= 0.0:
                                    in_run_util_samples.append(float(u_in))
                                if math.isfinite(p_in) and p_in >= 0.0:
                                    in_run_perf_samples.append(float(p_in))
                        except Exception:
                            pass

                    try:
                        while True:
                            try:
                                child_rc = proc.wait(timeout=0.2)
                                if not in_run_perf_samples:
                                    _sample_in_run()
                                break
                            except subprocess.TimeoutExpired:
                                _sample_in_run()
                    finally:
                        if in_run_sess is not None:
                            in_run_sess.close()
                    if win32_ok:
                        sys1 = bench_ac.read_system_times()
                        wrap1 = bench_ac.read_process_cpu_100ns(cur_proc)
                        if child_handle is not None:
                            child_cpu = bench_ac.read_process_cpu_100ns(wintypes.HANDLE(child_handle))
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

            payload_path = Path(child_dir) / "performance.json"
            post_ac, post_windows = bench_ac.sample_post_telemetry_settled(1.0, 1.0)
            in_run_perf_min = min(in_run_perf_samples) if in_run_perf_samples else -1.0
            in_run_perf_mean = (
                (sum(in_run_perf_samples) / len(in_run_perf_samples))
                if in_run_perf_samples
                else -1.0
            )
            in_run_def_max = max(in_run_def_samples) if in_run_def_samples else -1.0
            in_run_def_mean = (
                (sum(in_run_def_samples) / len(in_run_def_samples))
                if in_run_def_samples
                else -1.0
            )
            in_run_util_mean = (
                (sum(in_run_util_samples) / len(in_run_util_samples))
                if in_run_util_samples
                else -1.0
            )
            in_run_str = (
                f"InRunPerf(n={len(in_run_perf_samples)}, min={in_run_perf_min:.2f}%, mean={in_run_perf_mean:.2f}%) "
                f"InRunDef(n={len(in_run_def_samples)}, max={in_run_def_max:.2f}%)"
                if (in_run_perf_samples or in_run_def_samples)
                else "InRunPerf(n=0) InRunDef(n=0)"
            )
            attempt_rec["child_rc"] = child_rc
            attempt_rec["bg_cpu_pct"] = bg_cpu_pct
            attempt_rec["in_run_perf"] = {
                "count": len(in_run_perf_samples),
                "min": in_run_perf_min,
                "mean": in_run_perf_mean,
            }
            attempt_rec["in_run_def"] = {
                "count": len(in_run_def_samples),
                "max": in_run_def_max,
                "mean": in_run_def_mean,
            }
            attempt_rec["in_run_util"] = {
                "count": len(in_run_util_samples),
                "mean": in_run_util_mean,
            }
            attempt_rec["post_ac"] = post_ac
            attempt_rec["post_windows"] = post_windows
            try:
                st = payload_path.stat()
            except OSError:
                payload_exists = False
                payload_bytes = "missing"
            else:
                payload_exists = stat.S_ISREG(st.st_mode)
                payload_bytes = str(st.st_size) if payload_exists else "not_regular"
            print(
                f"ATTEMPT {attempt}/{total_attempts} POST: "
                f"rc={child_rc} bytes={payload_bytes} "
                f"ACLineStatus={post_ac} BgCPU={bg_cpu_pct:.2f}% {in_run_str}",
                flush=True,
            )
            if child_rc != 0:
                attempt_rec["outcome"] = "CHILD_FAILED"
                bench_ac.write_telemetry_sidecar(out_path, {**telemetry_base, "final_verdict": "CHILD_FAILED", "exit_code": child_rc})
                return child_rc
            if post_ac == 0 and not allow_battery:
                attempt_rec["outcome"] = "BATTERY_TRANSITION_DURING_RUN"
                bench_ac.write_telemetry_sidecar(out_path, {**telemetry_base, "final_verdict": "BATTERY_TRANSITION_DURING_RUN", "exit_code": 3})
                return 3

            if not payload_exists:
                exc_msg = f"missing R2B JSON payload at {payload_path}"
                attempt_rec["outcome"] = "INVALID_JSON"
                attempt_rec["error"] = exc_msg
                print(f"ERROR: invalid R2B JSON output: {exc_msg}", file=sys.stderr, flush=True)
                bench_ac.write_telemetry_sidecar(
                    out_path,
                    {**telemetry_base, "final_verdict": "INVALID_JSON", "exit_code": 1},
                )
                return 1

            try:
                payload_raw = payload_path.read_bytes()
                summary = summarize_r2b_json(payload_path, raw_bytes=payload_raw)
            except (OSError, json.JSONDecodeError, UnicodeDecodeError, ValueError, KeyError, TypeError, OverflowError) as exc:
                attempt_rec["outcome"] = "INVALID_JSON"
                attempt_rec["error"] = str(exc)
                print(f"ERROR: invalid R2B JSON output: {exc}", file=sys.stderr, flush=True)
                bench_ac.write_telemetry_sidecar(
                    out_path,
                    {**telemetry_base, "final_verdict": "INVALID_JSON", "exit_code": 1},
                )
                return 1
            attempt_rec["payload_sha256"] = summary.get("payload_sha256")
            attempt_rec["summary"] = summary
            print(f"ATTEMPT {attempt}/{total_attempts} SUMMARY: {json.dumps(summary)}", flush=True)

            post_ac_ok = bench_ac.ac_is_ok(post_ac, allow_battery)
            post_bg_ok = bench_ac.bg_cpu_is_ok(bg_cpu_pct, args.bg_cpu_max)
            have_two_windows = len(post_windows) == 2
            post_def_ok = have_two_windows and all(bench_ac.defender_is_ok(float(w["def"]), args.defender_max) for w in post_windows)
            post_util_ok = have_two_windows and all(bench_ac.utility_is_ok(float(w["util"]), args.utility_max) for w in post_windows)
            post_perf_ok = have_two_windows and all(bench_ac.perf_is_ok(float(w["perf"]), args.min_perf_pct, float(w["util"])) for w in post_windows)
            in_run_perf_ok = (not win32_ok) or args.min_perf_pct <= 0.0 or (len(in_run_perf_samples) > 0 and in_run_perf_mean >= args.min_perf_pct)
            in_run_def_ok = (not win32_ok) or args.defender_max <= 0.0 or (len(in_run_def_samples) > 0 and bench_ac.defender_is_ok(in_run_def_max, args.defender_max))
            attempt_rec["checks"] = {
                "post_ac_ok": post_ac_ok,
                "post_bg_ok": post_bg_ok,
                "have_two_windows": have_two_windows,
                "post_def_ok": post_def_ok,
                "post_util_ok": post_util_ok,
                "post_perf_ok": post_perf_ok,
                "in_run_perf_ok": in_run_perf_ok,
                "in_run_def_ok": in_run_def_ok,
            }
            if post_ac_ok and post_bg_ok and post_def_ok and post_util_ok and post_perf_ok and in_run_perf_ok and in_run_def_ok:
                _promote_bytes_inherited_acl(payload_raw, out_path)
                diag = summary.get("r2b_work_diagnostics") or {}
                work_audited = int(diag.get("work_audited_ticks", 0))
                work_funded = int(diag.get("work_funded_ticks", 0))
                work_fresh = int(diag.get("work_fresh_paid_ticks", 0))
                work_escrow = int(diag.get("work_escrow_only_ticks", 0))
                work_funded_aud = int(diag.get("work_funded_audited_ticks", 0))
                work_peel_aud = int(diag.get("work_peel_only_ticks", 0))
                work_pos_sum = float(diag.get("work_pos_j_sum", -1.0))
                work_deb_sum = float(diag.get("work_debited_j_sum", -1.0))
                work_ok = (
                    diag.get("work_audit_active") is True
                    and diag.get("work_closure_ok") is True
                    and diag.get("diag_hash_matches_timed") is True
                    and diag.get("work_closure_violations") == 0
                    and diag.get("work_unaudited_ticks") == 0
                    and diag.get("work_nonfinite_ticks") == 0
                    and diag.get("work_zero_budget_ticks") == 0
                    and float(diag.get("work_max_excess_j", 1.0)) == 0.0
                    and work_audited > 0
                    and work_fresh + work_escrow == work_funded
                    and work_funded_aud + work_peel_aud == work_funded
                    and work_funded_aud <= work_audited
                    and int(diag.get("audited_leg_oct_budget_fallbacks", 0)) <= work_funded_aud
                    and work_pos_sum >= 0.0
                    and work_deb_sum >= 0.0
                    and work_pos_sum <= work_deb_sum
                    and (work_funded_aud > 0 or (work_deb_sum == 0.0 and work_pos_sum == 0.0))
                    and diag.get("timed_audited_quad_hits", 0) > 0
                    and diag.get("timed_audited_leg_oct_hits", 0) > 0
                )
                bench_ok = (
                    summary.get("passed") is True
                    and summary.get("cpu_budget_pass") is True
                    and summary.get("measured_8thread_tps_pass") is True
                    and summary.get("xpbd_r2b_pass") is True
                    and work_ok
                    and summary.get("observed_all_phases") is True
                    and summary.get("seeded_viral_strains_ok") is True
                    and summary.get("geo_l2_weather_refreshed") is True
                    and summary.get("workload_hashes_match") is True
                    and summary.get("world_audit_passed") is True
                    and float(summary.get("measured_8thread_saturated_tps") or 0.0) >= bench_ac.FROZEN_TPS_MIN
                    and float(summary.get("wall_derived_total_core_ms") or float("inf")) <= bench_ac.FROZEN_TOTAL_BUDGET_MS
                )
                verdict = "CLEAN_OK" if bench_ok else "BENCH_GATE_FAILED"
                rc = 0 if bench_ok else 5
                attempt_rec["outcome"] = verdict
                attempt_rec["reasons"] = []
                print(f"{verdict}: wrote {out_path}", flush=True)
                bench_ac.write_telemetry_sidecar(out_path, {**telemetry_base, "payload_sha256": summary.get("payload_sha256"), "final_verdict": verdict, "exit_code": rc})
                return rc

            contended_path = _save_unique_contended_bytes(payload_raw, out_path, attempt)
            attempt_rec["outcome"] = "POST_CONTENDED"
            attempt_rec["contended_path"] = str(contended_path)
            print(f"POST_CONTENDED, saved {contended_path}", flush=True)

    print("EXHAUSTED_RETRIES_CONTENDED", flush=True)
    bench_ac.write_telemetry_sidecar(out_path, {**telemetry_base, "final_verdict": "EXHAUSTED_RETRIES_CONTENDED", "exit_code": 4})
    return 4


if __name__ == "__main__":
    raise SystemExit(main())
