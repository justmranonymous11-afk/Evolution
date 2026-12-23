import ctypes
import datetime
import hashlib
import json
import math
import pathlib
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from ctypes import wintypes

REPO = pathlib.Path(r"C:\Users\George\.gemini\antigravity\scratch\evolution\Evolution")
SCRATCH = pathlib.Path(r"C:\Users\George\.gemini\antigravity\brain\d983f592-949f-4cbd-a00c-10cf2344e7aa\scratch")
OUT_DIR = SCRATCH / "bench_m3c2c_w31"
MIRROR_BENCH = REPO / "scratch" / "bench_m3c2c_w31"
SCRATCH_EVID = SCRATCH / "w31_evidence"
EVID_DIR = REPO / "scratch" / "w31_evidence"
EXE_REL = "target/release/verification.exe"
EXE_PATH = REPO / "target" / "release" / "verification.exe"
EXPECTED_EXE_SHA256 = "19B9C72E115F143532B3B18D98FEE87D7E3E9487E7FCE49AB8B8DB4B114A4AF8"
EXPECTED_EXE_BYTES = 11873280
CONTENDED_SAVED_RE = re.compile(r"POST_CONTENDED\s*\(.*\),\s*saved\s+(\S+)")
BASE_COMMIT = "3721de77fee046291cb1fb0fa936d542f074d836"

EXPECTED_MODIFIED = sorted([
    "scripts/static_audit.py",
    "sim-geo/src/events.rs",
    "sim-geo/src/jobs.rs",
    "sim-geo/src/lib.rs",
    "sim-geo/src/tests.rs",
    "sim-life/src/brain.rs",
    "sim-life/src/lib.rs",
    "sim-life/src/mechanics.rs",
    "sim-life/src/mechanics/proto3_simd.rs",
    "sim-life/src/mechanics/quad_avx2.rs",
    "sim-life/src/senses.rs",
    "sim-life/src/simd4.rs",
    "sim-life/src/simd4_math.rs",
    "sim-patho/src/field.rs",
    "sim-patho/src/host.rs",
    "sim-patho/src/lib.rs",
    "sim-patho/src/strain.rs",
    "sim-world/src/lib.rs",
    "sim-world/src/ocean_chem.rs",
    "verification/src/main.rs",
    "world-server/src/history.rs",
])
FROZEN_FILES = [
    "verification/gates.toml",
    "sim-world/src/flux.rs",
    "Cargo.toml",
    "Cargo.lock",
    "verification/src/bench.rs",
    "artifacts/performance.json",
    "artifacts/static_audit.json",
    "scripts/bench_ac.py",
]

REP_SUMMARY_KEYS = [
    "measured_8thread_saturated_tps",
    "host_parallel_saturated_tps",
    "wall_core_ms_per_tick",
    "live_evolved_ticks_per_second",
    "max_phase_overrun_factor",
    "cpu_budget_pass",
    "workload_hashes_match",
    "world_audit_passed",
    "passed",
]

PROFILE_SUMMARY_KEYS = [
    "measured_8thread_raw_tps",
    "measured_8thread_prof_tps",
    "wall_1core_ms_per_tick",
    "wall_8thread_raw_ms_per_tick",
    "overall_speedup_1t_to_8t",
    "ab_epoch_same_vab",
    "workload_hashes_match",
    "world_audit_passed",
]

SCHEDULE = [
    ("saturation-bench", "rep1.json", 90),
    ("saturation-bench", "rep2.json", 60),
    ("saturation-bench", "rep3.json", 60),
    ("saturation-bench", "rep4.json", 60),
    ("saturation-bench", "rep5.json", 60),
    ("profile-8t", "profile_8t.json", 60),
]

ALL_STAGE_FILES = ("rep1.json", "rep2.json", "rep3.json", "rep4.json", "rep5.json", "profile_8t.json")

BATCH_RERUN_POLICY = {
    "outer_max_attempts": 1,
    "inner_bench_ac_retries": 2,
    "inner_max_attempts_per_stage": 3,
    "inner_retry_trigger": "outcome_blind_post_host_telemetry_only (post_ac_ok && post_def_ok && post_util_ok in scripts/bench_ac.py:355-359; clean attempts failing TPS exit 0 and are never retried)",
    "auto_rerun_on_fail": False,
    "rerun_rationale": "M3C-2c-w31 builds a new binary (verification.exe SHA-256 19B9C72E115F143532B3B18D98FEE87D7E3E9487E7FCE49AB8B8DB4B114A4AF8, 11,873,280 B) across the same 21 modified tracked files and 0 frozen diff bytes after w30 exited OUTER_EXIT_CODE=4 (initial_wait_for_quiet_timeout_600s, 0 stages attempted under Defender activity and ac_line_status=0) and read-only w30 pre-review returned Carbon PRECHECK_APPROVE (1 minor), Sol rc=1 content filter, and Astra 6.2 xhigh PRECHECK_REJECT (12 edge-case findings). Wave 31 fixes all 12 Astra findings + Carbon Minor (active-immunity gating on memory classification, negative ATP admission + Phase A/B rollback, atomic step_field_advected_inner, snapshot-verified coalescent prune cache, checked_add staging across patho/clade/excision/death-origin counters, deposit_particles unknown-strain + checked overflow_detritus + pre-prune insert_custom duplicate check, 128-bit burst split + ULP-safe ATP debit, preserved pending_death_origins on mismatch, checked u64 event windows, generalized semicolon-less block/depth/reassignment checks in static_audit.py, and strict unwind/non-GPR rsp-alias/summary checks in audit_disasm_w31.py); passes 355/355 workspace tests with 0 warnings, 0 static findings (116/116 self-tests), and 31/31 disasm probes (10,097,571 .text bytes, 0 errors). Uses outcome-blind wait_for_quiet consecutive=4 / max_wait_s=600, settle_schedule_s=[90,60,60,60,60,60], fail_fast disabled, and frozen scripts/bench_ac.py default --retries 2 (--retry-settle 60).",
}


def _finite_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def _reject_nonfinite_const(tok: str):
    raise ValueError(f"non-finite JSON constant rejected: {tok}")


def _strict_parse_float(tok: str) -> float:
    val = float(tok)
    if not math.isfinite(val):
        raise ValueError(f"non-finite JSON float literal rejected: {tok}")
    return val


def load_json_strict(path: pathlib.Path):
    return json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=_reject_nonfinite_const,
        parse_float=_strict_parse_float,
    )


class _PdhValDouble(ctypes.Structure):
    _fields_ = [("CStatus", wintypes.DWORD), ("doubleValue", ctypes.c_double)]


class PdhSampler:
    """In-process zero-WMI English PDH sampler (~0.01% CPU)."""

    PDH_FMT_DOUBLE = 0x00000200
    PATHS = {
        "utility_pct": r"\Processor Information(_Total)\% Processor Utility",
        "perf_pct": r"\Processor Information(_Total)\% Processor Performance",
        "msmpeng_pct": r"\Process(MsMpEng)\% Processor Time",
        "thrm_k": r"\Thermal Zone Information(\_TZ.THRM)\Temperature",
    }

    def __init__(self) -> None:
        self.pdh = ctypes.WinDLL("pdh")
        self.q = wintypes.HANDLE()
        rc = self.pdh.PdhOpenQueryW(None, 0, ctypes.byref(self.q))
        if rc != 0:
            raise RuntimeError(f"PdhOpenQueryW failed: 0x{rc & 0xFFFFFFFF:08x}")
        self.handles: dict[str, wintypes.HANDLE] = {}
        for k, path in self.PATHS.items():
            h = wintypes.HANDLE()
            if self.pdh.PdhAddEnglishCounterW(self.q, path, 0, ctypes.byref(h)) == 0:
                self.handles[k] = h
        self.pdh.PdhCollectQueryData(self.q)

    def sample(self) -> dict[str, float | None]:
        out: dict[str, float | None] = {k: None for k in self.PATHS}
        if self.pdh.PdhCollectQueryData(self.q) != 0:
            return out
        val = _PdhValDouble()
        for k, h in self.handles.items():
            rc = self.pdh.PdhGetFormattedCounterValue(
                h, self.PDH_FMT_DOUBLE, None, ctypes.byref(val)
            )
            if rc == 0 and val.CStatus == 0 and math.isfinite(float(val.doubleValue)):
                out[k] = float(val.doubleValue)
        return out

    def close(self) -> None:
        if self.q:
            self.pdh.PdhCloseQuery(self.q)
            self.q = wintypes.HANDLE()


def sha256_upper(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest().upper()


def utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def collect_git_untracked_summary(repo: pathlib.Path = REPO) -> dict:
    out = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=str(repo),
        text=True,
    )
    untracked = []
    modified_or_staged = []
    prefix_counts: Counter[str] = Counter()
    for raw in out.splitlines():
        if not raw.strip():
            continue
        code = raw[:2]
        path = raw[3:].strip()
        if code == "??":
            untracked.append(path)
            parts = path.split("/")
            bucket = "/".join(parts[:2]) if len(parts) >= 2 else parts[0]
            prefix_counts[bucket] += 1
        else:
            modified_or_staged.append(f"{code} {path}")
    return {
        "untracked_total": len(untracked),
        "by_prefix": dict(sorted(prefix_counts.items())),
        "untracked_paths": sorted(untracked),
        "tracked_changes": sorted(modified_or_staged),
    }


def check_ac_line_online() -> tuple[int, dict]:
    p = subprocess.run(
        [sys.executable, "-B", "scripts/bench_ac.py", "--check-only"],
        cwd=str(REPO),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    info = {}
    try:
        info = json.loads(p.stdout.strip().splitlines()[-1])
    except Exception:
        info = {"raw": p.stdout.strip()}
    return p.returncode, info


def format_quiet_line(label: str, rec: dict, consecutive: int) -> str:
    msm = rec.get("msmpeng_pct")
    uti = rec.get("utility_pct")
    perf = rec.get("perf_pct")
    thrm = rec.get("thrm_k")
    return (
        f"[QUIET {label} {rec['elapsed_s']:.1f}s streak={rec['streak']}/{consecutive}] "
        f"MsMpEng={f'{msm:.2f}%' if msm is not None else 'N/A'} "
        f"Utility={f'{uti:.2f}%' if uti is not None else 'N/A'} "
        f"Perf={f'{perf:.2f}%' if perf is not None else 'N/A'} "
        f"ThrmK={f'{thrm:.1f}' if thrm is not None else 'N/A'}"
    )


def wait_for_quiet(
    sampler: PdhSampler,
    log_file,
    label: str,
    consecutive: int = 4,
    interval_s: float = 10.0,
    max_wait_s: float = 600.0,
    defender_max: float = 4.5,
    utility_max: float = 4.5,
) -> tuple[bool, list[dict]]:
    t0 = time.monotonic()
    streak = 0
    history: list[dict] = []
    time.sleep(1.0)
    sampler.sample()
    while True:
        time.sleep(interval_s)
        s = sampler.sample()
        msm = s.get("msmpeng_pct")
        uti = s.get("utility_pct")
        msm_ok = (msm is not None) and (msm <= defender_max)
        uti_ok = (uti is not None) and (uti <= utility_max)
        ok = msm_ok and uti_ok
        streak = (streak + 1) if ok else 0
        rec = {
            "utc": utc_now_iso(),
            "elapsed_s": round(time.monotonic() - t0, 2),
            "streak": streak,
            "ok": ok,
            **s,
        }
        history.append(rec)
        msg = format_quiet_line(label, rec, consecutive)
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()
        if streak >= consecutive:
            return True, history
        if time.monotonic() - t0 >= max_wait_s:
            return False, history


def parse_contended_saved_path(line: str) -> str | None:
    m = CONTENDED_SAVED_RE.search(line.rstrip("\r\n"))
    if not m:
        return None
    return m.group(1).strip()


def run_cmd_with_pdh(
    cmd: list[str],
    log_file,
    sampler: PdhSampler,
    label: str,
    expected_out_dir: pathlib.Path,
    cwd: pathlib.Path = REPO,
    poll_s: float = 2.0,
) -> tuple[int, list[dict], list[str], float]:
    print(f"[RUN {utc_now_iso()}] {' '.join(str(c) for c in cmd)}", flush=True)
    log_file.write(f"\n=== RUN {utc_now_iso()}: {' '.join(str(c) for c in cmd)} ===\n")
    log_file.flush()

    stop_ev = threading.Event()
    samples: list[dict] = []
    saved_names: list[str] = []
    t0 = time.monotonic()

    def _poll_loop() -> None:
        while not stop_ev.wait(poll_s):
            try:
                s = sampler.sample()
                samples.append(
                    {
                        "utc": utc_now_iso(),
                        "t_rel_s": round(time.monotonic() - t0, 2),
                        **s,
                    }
                )
            except Exception as exc:
                samples.append({"utc": utc_now_iso(), "t_rel_s": round(time.monotonic() - t0, 2), "err": str(exc)})

    th = threading.Thread(target=_poll_loop, name=f"pdh-{label}", daemon=True)
    th.start()
    try:
        proc = subprocess.Popen(
            [str(c) for c in cmd],
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log_file.write(line)
            log_file.flush()
            saved = parse_contended_saved_path(line)
            if saved is not None:
                sp = pathlib.Path(saved).resolve()
                assert sp.parent == expected_out_dir.resolve(), f"contended parent mismatch: {sp} vs {expected_out_dir}"
                saved_names.append(sp.name)
        rc = proc.wait()
    finally:
        stop_ev.set()
        th.join(timeout=5.0)
    elapsed_s = round(time.monotonic() - t0, 3)
    log_file.write(f"=== EXIT {rc} at {utc_now_iso()} (elapsed={elapsed_s}s pdh_samples={len(samples)}) ===\n")
    log_file.flush()
    return rc, samples, saved_names, elapsed_s


def build_expected_in_repo_rels(
    repo: pathlib.Path,
    evid_dir: pathlib.Path,
    mirror_bench: pathlib.Path,
    stage_dst_names: list[str],
    run_rc: int,
    completed_stage_names: list[str],
    logged_contended_names: list[str],
) -> set[str]:
    all_stages = set(ALL_STAGE_FILES)
    completed_set = set(completed_stage_names)
    assert len(completed_stage_names) == len(completed_set), f"duplicate completed stages: {completed_stage_names}"
    if run_rc == 0:
        assert completed_set == all_stages, f"incomplete stage set for run_rc=0: {sorted(completed_set)}"
    else:
        assert completed_set.issubset(all_stages), f"unexpected stages: {sorted(completed_set - all_stages)}"
    expected = {EXE_REL}
    expected.add((evid_dir / "prior_history_summary.json").relative_to(repo).as_posix())
    for dst_name in stage_dst_names:
        expected.add((evid_dir / dst_name).relative_to(repo).as_posix())
    for bname in ("protocol.json", "batch.log", "during_telemetry.json", "manifest.json"):
        expected.add((mirror_bench / bname).relative_to(repo).as_posix())
    for rname in completed_stage_names:
        expected.add((mirror_bench / rname).relative_to(repo).as_posix())
    for cname in logged_contended_names:
        expected.add((mirror_bench / cname).relative_to(repo).as_posix())
    return expected


def summarize_pdh_samples(samples: list[dict], duration_s: float | None = None) -> dict:
    summary: dict = {
        "window_mode": "in_proc_window_coarse_2s_context",
        "duration_s": duration_s,
        "sample_count": len(samples),
    }
    for k in ("utility_pct", "perf_pct", "msmpeng_pct", "thrm_k"):
        vals = [float(s[k]) for s in samples if _finite_num(s.get(k))]
        if vals:
            summary[k] = {
                "min": min(vals),
                "mean": statistics.mean(vals),
                "median": statistics.median(vals),
                "max": max(vals),
            }
        else:
            summary[k] = None
    return summary


def summarize_json(path: pathlib.Path, keys: list[str]) -> dict:
    data = load_json_strict(path)
    out = {
        "sha256": sha256_upper(path),
        "bytes": path.stat().st_size,
    }
    for k in keys:
        out[k] = data.get(k)
    return out


def compute_gate_evaluation(run_rc: int, files_summary: dict, rep_tps: list[float]) -> tuple[bool, bool, bool]:
    rep_names = ("rep1.json", "rep2.json", "rep3.json", "rep4.json", "rep5.json")
    rep_tps_finite = len(rep_tps) == 5 and all(_finite_num(v) for v in rep_tps)
    rep_ok = rep_tps_finite and all(
        f in files_summary
        and files_summary[f].get("passed") is True
        and files_summary[f].get("cpu_budget_pass") is True
        and _finite_num(files_summary[f].get("max_phase_overrun_factor"))
        and float(files_summary[f]["max_phase_overrun_factor"]) <= 1.5
        and files_summary[f].get("workload_hashes_match") is True
        and files_summary[f].get("world_audit_passed") is True
        and _finite_num(files_summary[f].get("measured_8thread_saturated_tps"))
        for f in rep_names
    )
    prof = files_summary.get("profile_8t.json", {})
    prof_raw = prof.get("measured_8thread_raw_tps")
    prof_ok = (
        prof.get("workload_hashes_match") is True
        and prof.get("world_audit_passed") is True
        and _finite_num(prof_raw)
    )
    min_tps = min(rep_tps) if rep_tps_finite else None
    median_tps = statistics.median(rep_tps) if rep_tps_finite else None
    gate_pass = (
        run_rc == 0
        and rep_ok
        and prof_ok
        and _finite_num(min_tps)
        and float(min_tps) >= 403.0
        and _finite_num(median_tps)
        and float(median_tps) >= 408.0
        and float(prof_raw) >= 408.0
    )
    return rep_ok, prof_ok, gate_pass


def build_prior_history() -> dict:
    history = {}
    for label, dname in [
        ("w12", "bench_m3c2c_w12"),
        ("w12fix4", "bench_m3c2c_w12fix4"),
        ("w13b", "bench_m3c2c_w13b"),
        ("w13c", "bench_m3c2c_w13c"),
        ("w13c_u5", "bench_m3c2c_w13c_u5"),
        ("w14", "bench_m3c2c_w14"),
        ("w15", "bench_m3c2c_w15"),
        ("w15_r2", "bench_m3c2c_w15_r2"),
        ("w15_r3", "bench_m3c2c_w15_r3"),
        ("w15_r4", "bench_m3c2c_w15_r4"),
        ("w15_r5", "bench_m3c2c_w15_r5"),
        ("w15_r6", "bench_m3c2c_w15_r6"),
        ("w15_r7", "bench_m3c2c_w15_r7"),
        ("w16", "bench_m3c2c_w16"),
        ("w17", "bench_m3c2c_w17"),
        ("w17_r2", "bench_m3c2c_w17_r2"),
        ("w18", "bench_m3c2c_w18"),
        ("w19", "bench_m3c2c_w19"),
        ("w20", "bench_m3c2c_w20"),
        ("w21", "bench_m3c2c_w21"),
        ("w22", "bench_m3c2c_w22"),
        ("w22_r2", "bench_m3c2c_w22_r2"),
        ("w23", "bench_m3c2c_w23"),
        ("w23_tail", "bench_m3c2c_w23_tail"),
        ("w24", "bench_m3c2c_w24"),
        ("w25", "bench_m3c2c_w25"),
        ("w26", "bench_m3c2c_w26"),
        ("w27", "bench_m3c2c_w27"),
        ("w27_r2", "bench_m3c2c_w27_r2"),
        ("w28", "bench_m3c2c_w28"),
        ("w28_r2", "bench_m3c2c_w28_r2"),
        ("w29", "bench_m3c2c_w29"),
        ("w30", "bench_m3c2c_w30"),
    ]:
        bdir = SCRATCH / dname
        mp = bdir / "manifest.json"
        if mp.exists():
            entry = json.loads(mp.read_text(encoding="utf-8"))
            if label == "w20":
                entry["adversarial_signoff_status"] = "REJECTED (Carbon APPROVE; Sol 6.2 REJECT; Astra 6.2 xhigh REJECT)"
            elif label == "w21":
                entry["adversarial_signoff_status"] = (
                    "NOT_SUBMITTED (benchmark halted OUTER_EXIT_CODE=4, GATE_PASS=False under --retries 0)"
                )
            elif label == "w22":
                entry["adversarial_signoff_status"] = (
                    "NOT_SUBMITTED (benchmark halted on rep4 with OUTER_EXIT_CODE=4 POST_CONTENDED Utility=10.6092% > 5.0% under --retries 0; all 4 attempted stages passed throughput: rep1=418.5247, rep2=425.4442, rep3=405.0048, rep4_contended=427.5129 TPS; same binary as w22_r2)"
                )
            elif label == "w22_r2":
                entry["adversarial_signoff_status"] = (
                    "REJECTED (3/3 VERDICT: REJECT — Astra 6.2 xhigh [4 findings], Sol 6.2 [6 findings], Carbon [Band-C rep4=382.5004 TPS + o.oxidized]; GATE_PASS=False OUTER_EXIT_CODE=1)"
                )
            elif label == "w23":
                entry["adversarial_signoff_status"] = (
                    "REJECTED (3/3 VERDICT: REJECT — Astra 6.2 xhigh [4 findings], Sol 6.2 [3 findings], Carbon [scratch throughput OUTER_EXIT_CODE=1]; technically clean on o.oxidized)"
                )
            elif label == "w24":
                entry["adversarial_signoff_status"] = (
                    "REJECTED (Carbon APPROVE; Sol 6.2 REJECT [4 findings]; Astra 6.2 xhigh REJECT [6 findings]; rep_tps=[422.52451797544734, 413.6681114887269, 425.91308444924783, 408.2421539366344, 403.8606554532232], min=403.8607, median=413.6681, max=425.9131, raw_8t=420.5159)"
                )
                entry["w24_verified_metrics"] = {
                    "rep_tps": [422.52451797544734, 413.6681114887269, 425.91308444924783, 408.2421539366344, 403.8606554532232],
                    "min": 403.8607,
                    "median": 413.6681,
                    "max": 425.9131,
                    "raw_8t": 420.5159,
                }
            elif label == "w25":
                entry["adversarial_signoff_status"] = (
                    "REJECTED (Carbon APPROVE; Astra 6.2 xhigh REJECT [10 findings]; Sol 6.2 SOL_RC=1 automated content filter; rep_tps=[420.9266305152076, 408.94411906408027, 424.83900924887797, 407.03586939999735, 413.12498063476653], min=407.0359, median=413.1250, max=424.8390, raw_8t=412.1666)"
                )
                entry["w25_verified_metrics"] = {
                    "rep_tps": [420.9266305152076, 408.94411906408027, 424.83900924887797, 407.03586939999735, 413.12498063476653],
                    "min": 407.0359,
                    "median": 413.1250,
                    "max": 424.8390,
                    "raw_8t": 412.1666,
                }
            elif label == "w26":
                entry["adversarial_signoff_status"] = (
                    "NOT_SUBMITTED (GATE_PASS=False, OUTER_EXIT_CODE=1, total_contended_retries=0; all 10 Astra Wave 25 remediations passed 351/351 workspace tests, static_audit 90/90, audit_disasm_w26 23/23; rep_tps=[402.63246136143874, 408.15415472231166, 395.04295166217406, 419.78829551521795, 402.1325592281568], min=395.0430, median=402.6325, max=419.7883, raw_8t=405.3578, wall_1core=13.2629 ms)"
                )
                entry["w26_verified_metrics"] = {
                    "rep_tps": [402.63246136143874, 408.15415472231166, 395.04295166217406, 419.78829551521795, 402.1325592281568],
                    "min": 395.0430,
                    "median": 402.6325,
                    "max": 419.7883,
                    "raw_8t": 405.3578,
                }
            elif label == "w27":
                entry["adversarial_signoff_status"] = (
                    "NOT_SUBMITTED (benchmark halted on rep1.json with OUTER_EXIT_CODE=4 EXHAUSTED_RETRIES_CONTENDED, 0 clean stages completed; attempt1=395.6618 TPS MsMpEng=80.85% Utility=17.73%, attempt2=386.4109 TPS Utility=6.06%, attempt3=358.8514 TPS MsMpEng=37.07% Utility=8.23%; same binary as w27_r2)"
                )
            elif label == "w27_r2":
                entry["adversarial_signoff_status"] = (
                    "NOT_SUBMITTED (GATE_PASS=False, OUTER_EXIT_CODE=1, total_contended_retries=0; single cold/tail-noise outlier rep1=394.3667 < 403 after 261s Defender settle storm while rep2..5=[417.7546, 425.2998, 430.8041, 416.8835]; min=394.3667, median=417.7546, max=430.8041, raw_8t=414.5781)"
                )
                entry["w27_r2_verified_metrics"] = {
                    "rep_tps": [394.3667179138001, 417.75456919060053, 425.29975325969, 430.80410933269786, 416.88352209254685],
                    "min": 394.3667,
                    "median": 417.7546,
                    "max": 430.8041,
                    "raw_8t": 414.5781,
                }
            elif label == "w28":
                entry["adversarial_signoff_status"] = (
                    "NOT_SUBMITTED (timed out in initial 300s wait_for_quiet pre-gate with OUTER_EXIT_CODE=4, 0 benchmark stages attempted; Utility 6.20-6.76% with MsMpEng bursts up to 13.92%; same binary as w28_r2; note archived run_w28_batch.py rerun_rationale duplicated 'w28' for 'w27'/'w27_r2' via replacement order, corrected in w28_r2 while prior_history_summary.json was unaffected)"
                )
            elif label == "w28_r2":
                entry["adversarial_signoff_status"] = (
                    "NOT_SUBMITTED (OUTER_EXIT_CODE=4, GATE_PASS=False, initial_wait_for_quiet_timeout_600s, 0 stages attempted during active Zoom call PID 5360 [Utility 8.45-9.39%]; same binary as w28, which also subsequently returned 3/3 PRECHECK_REJECT in read-only Wave 28 pre-review via w28_precheck_astra_out.md, w28_precheck_sol_out.md, and Carbon subagent, remediated in Wave 29)"
                )
            elif label == "w29":
                entry["adversarial_signoff_status"] = (
                    "NOT_SUBMITTED (RUN_RC=0, OUTER_EXIT_CODE=1, GATE_PASS=False, total_contended_retries=0; rep_tps=[204.68524526409516, 208.77385159702212, 200.04413473722641, 211.29218043956035, 210.37275751679942], min=200.0441, median=208.7739, max=211.2922, raw_8t=232.1776; diagnosed to eager whole-world clone in step_patho_hosts inflating patho_hosts 0.0172->1.6410 ms 8t and bookkeeping tracing span count 344 vs 352; xpbd 1.6832 ms 8t vs w27_r2 1.6914 ms)"
                )
            elif label == "w30":
                entry["adversarial_signoff_status"] = (
                    "NOT_SUBMITTED_TO_SIGN_OFF (OUTER_EXIT_CODE=4, GATE_PASS=False, initial_wait_for_quiet_timeout_600s, 0 stages attempted; ac_line_status=0 battery & Defender surge; read-only w30 pre-review: Carbon PRECHECK_APPROVE [1 minor], Sol rc=1 content filter, Astra 6.2 xhigh PRECHECK_REJECT [12 findings], remediated in Wave 31; evidence_hashes.json SHA-256 F1BA99BE022FCFB2FE8A5C8051D7A005D24E6A27E10A335FFFAE443BEAB85875)"
                )
            history[label] = entry
        elif bdir.exists():
            files = {}
            for p in sorted(bdir.glob("*.json")):
                if p.name not in ("protocol.json", "during_telemetry.json"):
                    keys = PROFILE_SUMMARY_KEYS if p.name.startswith("profile") else REP_SUMMARY_KEYS
                    files[p.name] = summarize_json(p, keys)
            history[label] = {"milestone": f"M3C-2c-{label}", "files": files}
    return history


def run_self_tests() -> None:
    good_files = {
        f"rep{i}.json": {
            "passed": True,
            "cpu_budget_pass": True,
            "max_phase_overrun_factor": 1.1,
            "workload_hashes_match": True,
            "world_audit_passed": True,
            "measured_8thread_saturated_tps": 410.0,
        }
        for i in range(1, 6)
    }
    good_files["profile_8t.json"] = {
        "workload_hashes_match": True,
        "world_audit_passed": True,
        "measured_8thread_raw_tps": 415.0,
    }
    assert compute_gate_evaluation(0, good_files, [410.0] * 5) == (True, True, True)

    for bad_val in (float("inf"), float("-inf"), float("nan"), True, None, "415.0"):
        bad_files = json.loads(json.dumps(good_files))
        bad_files["profile_8t.json"]["measured_8thread_raw_tps"] = bad_val
        assert compute_gate_evaluation(0, bad_files, [410.0] * 5)[2] is False

    for bad_tps in ([float("inf"), 410.0, 410.0, 410.0, 410.0], [float("nan"), 410.0, 410.0, 410.0, 410.0], [410.0, True, 410.0, 410.0, 410.0]):
        assert compute_gate_evaluation(0, good_files, bad_tps)[2] is False

    bad_overrun = json.loads(json.dumps(good_files))
    bad_overrun["rep1.json"]["max_phase_overrun_factor"] = float("nan")
    assert compute_gate_evaluation(0, bad_overrun, [410.0] * 5)[2] is False

    with tempfile.TemporaryDirectory() as td:
        tp = pathlib.Path(td)
        for idx, raw in enumerate(['{"measured_8thread_raw_tps": 1e400}', '{"measured_8thread_raw_tps": Infinity}', '{"measured_8thread_raw_tps": NaN}']):
            fp = tp / f"bad_{idx}.json"
            fp.write_text(raw, encoding="utf-8")
            raised = False
            try:
                summarize_json(fp, PROFILE_SUMMARY_KEYS)
            except ValueError:
                raised = True
            assert raised, f"summarize_json failed to reject {raw}"

    assert parse_contended_saved_path("POST_CONTENDED (Utility=8.12% > 5.00%), saved C:\\tmp\\rep1_contended_a1.json") == "C:\\tmp\\rep1_contended_a1.json"
    assert len(EXPECTED_MODIFIED) == 21 and "sim-geo/src/events.rs" in EXPECTED_MODIFIED
    assert "same_binary_as" not in BATCH_RERUN_POLICY
    rr = BATCH_RERUN_POLICY["rerun_rationale"]
    assert "w31 w31" not in rr and "w30 w30" not in rr and "M3C-2c-w31" in rr
    exp = build_expected_in_repo_rels(
        REPO,
        EVID_DIR,
        MIRROR_BENCH,
        ["m3c2c_w31.diff", "step2_w31_summary.json"],
        0,
        list(ALL_STAGE_FILES),
        [],
    )
    assert EXE_REL in exp
    assert "scratch/w31_evidence/prior_history_summary.json" in exp
    print("UNIT_CHECKS_ALL_OK=true")


def run_batch_inner() -> int:
    if not EXE_PATH.exists():
        raise RuntimeError(f"missing {EXE_PATH}")

    exe_bytes_before = EXE_PATH.stat().st_size
    exe_sha_before = sha256_upper(EXE_PATH)
    if exe_sha_before != EXPECTED_EXE_SHA256 or exe_bytes_before != EXPECTED_EXE_BYTES:
        raise RuntimeError(
            f"exe mismatch before: sha={exe_sha_before} bytes={exe_bytes_before} "
            f"!= ({EXPECTED_EXE_SHA256}, {EXPECTED_EXE_BYTES})"
        )

    git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(REPO), text=True).strip()
    assert git_head == BASE_COMMIT, f"unexpected HEAD: {git_head} != {BASE_COMMIT}"
    modified = sorted(
        line.strip()
        for line in subprocess.check_output(["git", "diff", "--name-only", BASE_COMMIT], cwd=str(REPO), text=True).splitlines()
        if line.strip()
    )
    assert modified == EXPECTED_MODIFIED, f"modified mismatch before run: {modified} != {EXPECTED_MODIFIED}"
    frozen_diff_before = subprocess.check_output(["git", "diff", BASE_COMMIT, "--", *FROZEN_FILES], cwd=str(REPO))
    assert len(frozen_diff_before) == 0, f"frozen files dirty before run! bytes={len(frozen_diff_before)}"
    p_diff_live = subprocess.run(
        ["git", "-c", "core.quotePath=false", "diff", "HEAD"],
        cwd=str(REPO),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    assert (SCRATCH / "m3c2c_w31.diff").read_bytes() == p_diff_live.stdout, (
        "m3c2c_w31.diff out of sync with live git diff HEAD stdout"
    )
    step2 = load_json_strict(SCRATCH / "step2_w31_summary.json")
    assert step2.get("ok") is True and step2.get("modified_count") == 21 and step2.get("frozen_diff_bytes") == 0, step2
    assert step2.get("verification_exe_sha256") == EXPECTED_EXE_SHA256, step2
    assert step2["static_audit_self_test"]["self_test"]["passed"] == 116 == step2["static_audit_self_test"]["self_test"]["total"]
    assert step2["workspace_tests"]["passed"] >= 355 and step2["workspace_tests"]["failed"] == 0
    ds_st = load_json_strict(SCRATCH / "disasm_w31_selftest.json")
    assert ds_st.get("ok") is True and ds_st.get("probes_passed") == 31 == ds_st.get("probes_total"), ds_st
    ds_sum = load_json_strict(SCRATCH / "disasm_w31_summary.json")
    assert ds_sum.get("exe_sha256") == EXPECTED_EXE_SHA256 and ds_sum.get("text_byte_mismatches") == 0
    assert ds_sum.get("text_section_vsize") == ds_sum.get("text_bytes_compared") == 10097571
    pre_untracked = collect_git_untracked_summary(REPO)

    assert not OUT_DIR.exists() or not any(OUT_DIR.glob("*.json")), f"stale JSON files in {OUT_DIR}"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    protocol_path = OUT_DIR / "protocol.json"
    protocol = {
        "milestone": "M3C-2c-w31",
        "utc_declared": utc_now_iso(),
        "git_head": git_head,
        "modified_file_count": len(modified),
        "modified_files": modified,
        "frozen_diff_bytes": len(frozen_diff_before),
        "exe_path": EXE_REL,
        "exe_bytes": exe_bytes_before,
        "exe_sha256": exe_sha_before,
        "av_prime": {
            "enabled": True,
            "cmd": [EXE_REL, "--help"],
            "when": "after_initial_ac_check_before_initial_wait_for_quiet",
        },
        "batch_rerun_policy": BATCH_RERUN_POLICY,
        "flags": {
            "utility_max_pct": 5.0,
            "defender_max_pct": 5.0,
            "retries": 2,
            "retry_settle_s": 60,
            "max_wait_s": 300,
            "no_warm": True,
            "pre_gate_quiet": {
                "consecutive": 4,
                "interval_s": 10,
                "max_wait_s": 600,
                "defender_max_pct": 4.5,
                "utility_max_pct": 4.5,
            },
            "diagnostic_during_polling": {
                "method": "in-process ctypes pdh.dll English counters",
                "window_mode": "in_proc_window_coarse_2s_context",
                "interval_s": 2.0,
                "counters": list(PdhSampler.PATHS.values()),
                "alters_acceptance_rule": False,
            },
            "fail_fast_rep1_clean_below_tps": None,
            "fail_fast_enabled": False,
        },
        "schedule": [
            {"mode": mode, "out": fname, "settle_s": settle_s}
            for mode, fname, settle_s in SCHEDULE
        ],
        "acceptance_gate": {
            "clean_reps": 5,
            "all_passed": True,
            "all_cpu_budget_pass": True,
            "max_phase_overrun_factor_max": 1.5,
            "all_workload_hashes_match": True,
            "all_world_audit_passed": True,
            "min_saturated_tps": 403.0,
            "median_saturated_tps": 408.0,
            "profile_8t_raw_tps": 408.0,
            "profile_8t_workload_hashes_match": True,
            "profile_8t_world_audit_passed": True,
            "finite_numbers_only": True,
        },
    }
    protocol_path.write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    print(f"Declared protocol at {protocol_path}", flush=True)

    log_path = OUT_DIR / "batch.log"
    utc_start = utc_now_iso()
    run_rc = 0
    fail_fast_reason = None
    during_telemetry: dict = {"utc_start": utc_start, "stages": {}}
    logged_contended_names: list[str] = []
    stage_attempt_counts: dict[str, int] = {}
    completed_stage_names: list[str] = []
    av_prime_info: dict = {"ran": False}
    sampler = PdhSampler()
    try:
        with log_path.open("w", encoding="utf-8") as log_file:
            ac_rc, ac_info = check_ac_line_online()
            log_file.write(f"[AC_CHECK] rc={ac_rc} info={json.dumps(ac_info)}\n")
            print(f"[AC_CHECK] rc={ac_rc} info={json.dumps(ac_info)}", flush=True)
            during_telemetry["ac_check_initial"] = {"rc": ac_rc, "info": ac_info}

            if ac_rc == 3 or ac_info.get("ac_line_status") == 0:
                run_rc = 3
                fail_fast_reason = f"battery_detected_initial_rc_{ac_rc}"
                print(f"ERROR: {fail_fast_reason}", file=sys.stderr)
                log_file.write(f"ERROR: {fail_fast_reason}\n")
                log_file.flush()
            else:
                av_t0 = time.monotonic()
                av_p = subprocess.run(
                    [str(EXE_PATH), "--help"],
                    cwd=str(REPO),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                av_prime_info = {
                    "ran": True,
                    "rc": av_p.returncode,
                    "duration_s": round(time.monotonic() - av_t0, 3),
                }
                during_telemetry["exe_av_prime"] = av_prime_info
                log_file.write(f"[AV_PRIME] {json.dumps(av_prime_info)}\n")
                log_file.flush()
                assert av_p.returncode == 0, f"verification.exe --help failed: {av_p.returncode}\n{av_p.stdout}"

                print(f"[{utc_now_iso()}] Initial wait_for_quiet pre-gate before batch...", flush=True)
                q_init_ok, q_init_hist = wait_for_quiet(sampler, log_file, "initial")
                during_telemetry["initial_wait_for_quiet"] = {"ok": q_init_ok, "history": q_init_hist}
                if not q_init_ok:
                    run_rc = 4
                    fail_fast_reason = "initial_wait_for_quiet_timeout_600s"
                else:
                    for mode, fname, settle_s in SCHEDULE:
                        ac_rc_i, ac_info_i = check_ac_line_online()
                        if ac_rc_i == 3 or ac_info_i.get("ac_line_status") == 0:
                            run_rc = 3
                            fail_fast_reason = f"battery_detected_before_{fname}_rc_{ac_rc_i}"
                            log_file.write(f"ERROR: {fail_fast_reason}\n")
                            log_file.flush()
                            break

                        print(f"[{utc_now_iso()}] Cooling settle {settle_s}s before {fname}...", flush=True)
                        log_file.write(f"[SETTLE {fname}] {settle_s}s at {utc_now_iso()}\n")
                        log_file.flush()
                        time.sleep(settle_s)

                        q_ok, q_hist = wait_for_quiet(sampler, log_file, fname)
                        if not q_ok:
                            during_telemetry["stages"][fname] = {
                                "wait_for_quiet": {"ok": False, "history": q_hist},
                                "rc": 4,
                                "samples": [],
                                "summary": None,
                            }
                            run_rc = 4
                            fail_fast_reason = f"wait_for_quiet_timeout_before_{fname}"
                            print(f"ERROR: {fail_fast_reason}", file=sys.stderr)
                            break

                        out_path = OUT_DIR / fname
                        cmd = [
                            sys.executable,
                            "-B",
                            "scripts/bench_ac.py",
                            "--exe",
                            EXE_REL,
                            "--mode",
                            mode,
                            "--out",
                            str(out_path),
                            "--settle",
                            "0",
                            "--max-wait",
                            "300",
                            "--retry-settle",
                            "60",
                            "--utility-max",
                            "5.0",
                            "--defender-max",
                            "5.0",
                            "--retries",
                            "2",
                            "--no-warm",
                        ]
                        rc, samples, stage_contended, elapsed_s = run_cmd_with_pdh(
                            cmd, log_file, sampler, fname, OUT_DIR
                        )
                        logged_contended_names.extend(stage_contended)
                        stage_attempt_counts[fname] = (1 if rc == 0 else 0) + len(stage_contended)
                        during_telemetry["stages"][fname] = {
                            "wait_for_quiet": {"ok": True, "history": q_hist},
                            "rc": rc,
                            "summary": summarize_pdh_samples(samples, duration_s=elapsed_s),
                            "samples": samples,
                        }
                        if rc != 0:
                            run_rc = rc
                            fail_fast_reason = f"bench_ac_failed_{fname}_rc_{rc}"
                            print(f"ERROR: {fail_fast_reason}", file=sys.stderr)
                            break
                        assert out_path.is_file(), f"bench_ac.py rc=0 but missing {out_path}"
                        completed_stage_names.append(fname)
    finally:
        sampler.close()

    utc_end = utc_now_iso()
    during_telemetry["utc_end"] = utc_end
    during_telemetry["run_rc"] = run_rc
    during_telemetry["fail_fast_reason"] = fail_fast_reason
    during_path = OUT_DIR / "during_telemetry.json"
    during_path.write_text(json.dumps(during_telemetry, indent=2) + "\n", encoding="utf-8")

    exe_sha_after = sha256_upper(EXE_PATH)
    git_status_short = subprocess.check_output(
        ["git", "status", "--short", "--untracked-files=no"], cwd=str(REPO), text=True
    ).strip()
    pre_manifest_untracked = collect_git_untracked_summary(REPO)

    files_summary = {}
    rep_tps = []
    rep_names = ("rep1.json", "rep2.json", "rep3.json", "rep4.json", "rep5.json")
    for fname in rep_names:
        p = OUT_DIR / fname
        if p.exists():
            s = summarize_json(p, REP_SUMMARY_KEYS)
            files_summary[fname] = s
            if _finite_num(s.get("measured_8thread_saturated_tps")):
                rep_tps.append(float(s["measured_8thread_saturated_tps"]))

    prof_p = OUT_DIR / "profile_8t.json"
    if prof_p.exists():
        files_summary["profile_8t.json"] = summarize_json(prof_p, PROFILE_SUMMARY_KEYS)

    assert set(completed_stage_names) == set(files_summary.keys()), (
        f"completed vs files_summary mismatch: {completed_stage_names} vs {sorted(files_summary)}"
    )

    log_text_lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    batch_log_contended_names = []
    log_attempt_counts: dict[str, int] = {}
    cur_log_stage: str | None = None
    for bline in log_text_lines:
        if bline.startswith("=== RUN ") and "--out " in bline:
            for m_out in re.finditer(r"--out\s+(\S+)", bline):
                cur_log_stage = pathlib.Path(m_out.group(1)).name
        elif cur_log_stage and re.match(r"^ATTEMPT\s+\d+/\d+\s+PRE:", bline):
            log_attempt_counts[cur_log_stage] = log_attempt_counts.get(cur_log_stage, 0) + 1
        saved = parse_contended_saved_path(bline)
        if saved is not None:
            bp = pathlib.Path(saved).resolve()
            assert bp.parent == OUT_DIR.resolve(), f"batch.log contended dir mismatch: {bp} vs {OUT_DIR}"
            batch_log_contended_names.append(bp.name)
    if run_rc == 0:
        assert stage_attempt_counts == log_attempt_counts, (
            f"stage_attempt_counts mismatch: {stage_attempt_counts} != {log_attempt_counts}"
        )
    else:
        stage_attempt_counts = log_attempt_counts
    assert len(logged_contended_names) == len(set(logged_contended_names)), f"duplicate contended names: {logged_contended_names}"
    assert sorted(logged_contended_names) == sorted(batch_log_contended_names), (
        f"stream vs batch.log contended mismatch: {logged_contended_names} != {batch_log_contended_names}"
    )
    for cname in logged_contended_names:
        assert (OUT_DIR / cname).is_file(), f"missing logged contended file in OUT_DIR: {cname}"
    disk_contended = {p.name for p in OUT_DIR.glob("*_contended_*.json")}
    assert disk_contended == set(logged_contended_names), (
        f"unlogged or stale contended files in OUT_DIR: disk={sorted(disk_contended)} logged={sorted(logged_contended_names)}"
    )

    contended_files = {}
    for cname in sorted(logged_contended_names):
        p = OUT_DIR / cname
        keys = PROFILE_SUMMARY_KEYS if cname.startswith("profile_8t") else REP_SUMMARY_KEYS
        contended_files[cname] = summarize_json(p, keys)

    min_tps = min(rep_tps) if len(rep_tps) == 5 else None
    median_tps = statistics.median(rep_tps) if len(rep_tps) == 5 else None
    max_tps = max(rep_tps) if len(rep_tps) == 5 else None
    rep_ok, prof_ok, gate_pass = compute_gate_evaluation(run_rc, files_summary, rep_tps)
    prof = files_summary.get("profile_8t.json", {})
    w1c = prof.get("wall_1core_ms_per_tick")
    p8t = prof.get("measured_8thread_prof_tps")
    prof_to_prof_speedup = (
        float(w1c) / (1000.0 / float(p8t))
        if _finite_num(w1c) and _finite_num(p8t) and float(p8t) > 0.0
        else None
    )
    outer_exit = run_rc if run_rc != 0 else (0 if gate_pass else 1)

    manifest = {
        "milestone": "M3C-2c-w31",
        "utc_start": utc_start,
        "utc_end": utc_end,
        "git_head": git_head,
        "git_status_short": git_status_short,
        "git_untracked_summary": {
            "pre_run": {k: v for k, v in pre_untracked.items() if k != "untracked_paths"},
            "pre_mirror": {k: v for k, v in pre_manifest_untracked.items() if k != "untracked_paths"},
        },
        "exe_path": EXE_REL,
        "exe_bytes": exe_bytes_before,
        "exe_sha256_before": exe_sha_before,
        "exe_sha256_after": exe_sha_after,
        "av_prime": av_prime_info,
        "batch_rerun_policy": BATCH_RERUN_POLICY,
        "utility_max_pct": 5.0,
        "defender_max_pct": 5.0,
        "retries": 2,
        "retry_settle_s": 60,
        "pre_gate_quiet_consecutive": 4,
        "stage_attempt_counts": stage_attempt_counts,
        "total_contended_retries": len(logged_contended_names),
        "settle_schedule_s": [s for _, _, s in SCHEDULE],
        "run_rc": run_rc,
        "outer_exit_code": outer_exit,
        "fail_fast_reason": fail_fast_reason,
        "rep_tps": rep_tps,
        "min_saturated_tps": min_tps,
        "median_saturated_tps": median_tps,
        "max_saturated_tps": max_tps,
        "profiled_to_profiled_speedup_1t_to_8t": prof_to_prof_speedup,
        "rep_ok": rep_ok,
        "prof_ok": prof_ok,
        "gate_pass": gate_pass,
        "pdh_stage_summaries": {
            k: v.get("summary") for k, v in during_telemetry.get("stages", {}).items()
        },
        "files": files_summary,
        "contended_files": contended_files,
    }

    manifest_path = OUT_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # Mirror OUT_DIR cleanly into REPO/scratch/bench_m3c2c_w31
    if MIRROR_BENCH.exists():
        shutil.rmtree(MIRROR_BENCH)
    MIRROR_BENCH.mkdir(parents=True, exist_ok=True)
    for src in sorted(OUT_DIR.iterdir()):
        if src.is_file():
            dst = MIRROR_BENCH / src.name
            dst.write_bytes(src.read_bytes())

    # Build W31 evidence directories cleanly in both <REPO>/scratch/w31_evidence and <SCRATCH>/w31_evidence
    for d in (EVID_DIR, SCRATCH_EVID):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    prior_bytes = (json.dumps(build_prior_history(), indent=2) + "\n").encode("utf-8")
    (EVID_DIR / "prior_history_summary.json").write_bytes(prior_bytes)
    (SCRATCH_EVID / "prior_history_summary.json").write_bytes(prior_bytes)

    stage_sources = [
        ("m3c2c_w31.diff", SCRATCH / "m3c2c_w31.diff"),
        ("step2_w31_summary.json", SCRATCH / "step2_w31_summary.json"),
        ("build_w31.log", SCRATCH / "build_w31.log"),
        ("test_w31.log", SCRATCH / "test_w31.log"),
        ("v6_archived_test_w31.log", SCRATCH / "v6_archived_test_w31.log"),
        ("v6_inspect_w31.log", SCRATCH / "v6_inspect_w31.log"),
        ("disasm_w31_summary.json", SCRATCH / "disasm_w31_summary.json"),
        ("disasm_w31_selftest.json", SCRATCH / "disasm_w31_selftest.json"),
        ("audit_disasm_w31.py", SCRATCH / "audit_disasm_w31.py"),
        ("static_audit_w31.json", SCRATCH / "static_audit_w31.json"),
        ("static_audit_w31_default.json", SCRATCH / "static_audit_w31_default.json"),
        ("run_w31_batch.py", SCRATCH / "run_w31_batch.py"),
        ("during_telemetry.json", during_path),
        ("protocol.json", protocol_path),
        ("manifest.json", manifest_path),
    ]
    for dst_name, src in stage_sources:
        assert src.exists(), f"missing evidence source: {src}"
        raw_ev = src.read_bytes()
        dst = EVID_DIR / dst_name
        sdst = SCRATCH_EVID / dst_name
        dst.write_bytes(raw_ev)
        sdst.write_bytes(raw_ev)
        assert sha256_upper(src) == sha256_upper(dst) == sha256_upper(sdst), f"mirror mismatch for {dst_name}"

    modified_after = sorted(
        line.strip()
        for line in subprocess.check_output(["git", "diff", "--name-only", BASE_COMMIT], cwd=str(REPO), text=True).splitlines()
        if line.strip()
    )
    frozen_diff_after = subprocess.check_output(["git", "diff", BASE_COMMIT, "--", *FROZEN_FILES], cwd=str(REPO))

    assert exe_sha_before == exe_sha_after == EXPECTED_EXE_SHA256, (
        f"exe hash changed: before={exe_sha_before}, after={exe_sha_after}"
    )
    assert modified_after == EXPECTED_MODIFIED, f"modified mismatch: {modified_after} != {EXPECTED_MODIFIED}"
    assert len(frozen_diff_after) == 0, f"frozen files modified! diff bytes={len(frozen_diff_after)}"

    with log_path.open("a", encoding="utf-8") as lf:
        lf.write(f"VALIDATION_PASSED=true\nOUTER_EXIT_CODE={outer_exit}\n")
        lf.flush()
    (MIRROR_BENCH / "batch.log").write_bytes(log_path.read_bytes())

    in_repo_hashes = {}
    in_repo_targets = [EXE_PATH]
    in_repo_targets.extend(sorted(p for p in EVID_DIR.iterdir() if p.is_file() and p.name != "evidence_hashes.json"))
    in_repo_targets.extend(sorted(p for p in MIRROR_BENCH.iterdir() if p.is_file()))
    for p in in_repo_targets:
        rel = p.relative_to(REPO).as_posix()
        in_repo_hashes[rel] = {
            "sha256": sha256_upper(p),
            "bytes": p.stat().st_size,
        }

    REQUIRED_PERM_FILES = (
        "disasm_w31.txt",
        "disasm_w31_summary.json",
        "disasm_w31_selftest.json",
        "audit_disasm_w31.py",
        "m3c2c_w31.diff",
        "step2_w31_summary.json",
        "build_w31.log",
        "test_w31.log",
        "v6_archived_test_w31.log",
        "v6_inspect_w31.log",
        "static_audit_w31.json",
        "static_audit_w31_default.json",
        "run_w31_batch.py",
        "pilot_w15_40k/pilot_20261126_40000.gnsz",
        "pilot_w15_40k/pilot_20261127_40000.gnsz",
        "pilot_w15_40k/pilot_20261128_40000.gnsz",
        "pilot_w15_40k/pilot_20261129_40000.gnsz",
        "pilot_w15_40k/pilot_20261130_40000.gnsz",
    )
    perm_hashes = {}
    for fname in REQUIRED_PERM_FILES:
        p = SCRATCH / fname
        assert p.exists(), f"missing required permanent scratch file: {p}"
        perm_hashes[fname] = {
            "sha256": sha256_upper(p),
            "bytes": p.stat().st_size,
        }

    expected_in_repo_rels = build_expected_in_repo_rels(
        REPO,
        EVID_DIR,
        MIRROR_BENCH,
        [dst_name for dst_name, _ in stage_sources],
        run_rc,
        completed_stage_names,
        logged_contended_names,
    )

    frozen_files_check = {}
    for frz in FROZEN_FILES:
        fp = REPO / frz
        frz_diff = subprocess.check_output(["git", "diff", BASE_COMMIT, "--", frz], cwd=str(REPO))
        assert len(frz_diff) == 0, f"frozen file {frz} non-zero diff!"
        frozen_files_check[frz] = {
            "sha256": sha256_upper(fp),
            "bytes": fp.stat().st_size,
            "git_diff_bytes": len(frz_diff),
        }

    post_untracked = collect_git_untracked_summary(REPO)
    hashes_payload = {
        "git_untracked_summary": post_untracked,
        "frozen_files_check": frozen_files_check,
        "in_repo_files": in_repo_hashes,
        "permanent_scratch_files": perm_hashes,
    }
    hashes_bytes = (json.dumps(hashes_payload, indent=2) + "\n").encode("utf-8")
    hashes_path = EVID_DIR / "evidence_hashes.json"
    hashes_path.write_bytes(hashes_bytes)
    (SCRATCH_EVID / "evidence_hashes.json").write_bytes(hashes_bytes)

    reloaded = json.loads(hashes_path.read_text(encoding="utf-8"))
    assert set(reloaded["permanent_scratch_files"]) == set(REQUIRED_PERM_FILES), (
        f"perm inventory mismatch: {sorted(reloaded['permanent_scratch_files'])} != {sorted(REQUIRED_PERM_FILES)}"
    )
    assert set(reloaded["in_repo_files"]) == expected_in_repo_rels, (
        f"in_repo inventory mismatch: missing={sorted(expected_in_repo_rels - set(reloaded['in_repo_files']))}, "
        f"extra={sorted(set(reloaded['in_repo_files']) - expected_in_repo_rels)}"
    )
    for section_name, base_dir, entries in [
        ("in_repo_files", REPO, reloaded["in_repo_files"]),
        ("permanent_scratch_files", SCRATCH, reloaded["permanent_scratch_files"]),
    ]:
        for rel, meta in entries.items():
            assert not rel.endswith("evidence_hashes.json"), f"self-entry forbidden: {rel}"
            fp = base_dir / rel
            assert fp.exists(), f"missing hashed file {section_name}:{rel}"
            assert fp.stat().st_size == meta["bytes"], f"size mismatch {rel}"
            assert sha256_upper(fp) == meta["sha256"], f"sha256 mismatch {rel}"

    print("\n=== WAVE 31 BATCH SUMMARY ===", flush=True)
    print(f"RUN_RC={run_rc} FAIL_FAST={fail_fast_reason} GATE_PASS={gate_pass} REP_OK={rep_ok} PROF_OK={prof_ok}", flush=True)
    print(f"MIN={min_tps} MEDIAN={median_tps} MAX={max_tps} RAW_8T={prof.get('measured_8thread_raw_tps')}", flush=True)
    print(
        f"WALL_1CORE={w1c} FROZEN_SPEEDUP={prof.get('overall_speedup_1t_to_8t')} "
        f"PROF_TO_PROF_SPEEDUP={prof_to_prof_speedup} AB_EPOCH={prof.get('ab_epoch_same_vab')}",
        flush=True,
    )
    print(f"EVIDENCE_HASHES_COUNT={len(reloaded['in_repo_files'])}+{len(reloaded['permanent_scratch_files'])} PARITY=100%", flush=True)
    print("VALIDATION_PASSED=true", flush=True)
    print(f"OUTER_EXIT_CODE={outer_exit}", flush=True)
    return outer_exit


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--self-test":
        run_self_tests()
        return 0
    try:
        run_self_tests()
        return run_batch_inner()
    except BaseException as exc:
        err_line = f"VALIDATION_PASSED=false ERROR={type(exc).__name__}: {exc}"
        print(err_line, file=sys.stderr, flush=True)
        try:
            if OUT_DIR.exists():
                with (OUT_DIR / "batch.log").open("a", encoding="utf-8") as lf:
                    lf.write(err_line + "\n")
                    lf.flush()
        except Exception:
            pass
        if isinstance(exc, KeyboardInterrupt):
            raise
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
