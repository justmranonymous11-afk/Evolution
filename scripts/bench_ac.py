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
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CANONICAL_PHASE_BUDGETS: dict[str, float] = {
    "xpbd": 8.0,
    "brains": 3.0,
    "vision": 3.0,
    "acoustics": 1.0,
    "metabolism_viral": 1.0,
    "l1_flux": 1.0,
    "l2_dev_weather": 1.0,
    "bookkeeping": 1.0,
    "planet": 1.0,
}
FROZEN_OVERRUN_MAX = 1.5
FROZEN_TOTAL_BUDGET_MS = 20.0
FROZEN_TPS_MIN = 400.0
FROZEN_REF_CORES = 8
FROZEN_PATHO_HOST_CADENCE = 32
FROZEN_PATHO_FIELD_CADENCE = 16
FROZEN_WEATHERING_CADENCE_TICKS = 1024
FROZEN_WEATHERING_REPS = 16
FROZEN_PROTOCOL_YEAR_TICKS = 524288
FROZEN_PLANET_WINDOW_TICKS = 589824
SATURATION_PHASE_SPANS: dict[str, tuple[str, ...]] = {
    "xpbd": ("xpbd",),
    "brains": ("brains",),
    "vision": ("vision",),
    "acoustics": ("acoustics",),
    "metabolism_viral": (
        "metabolism",
        "meta_holling",
        "meta_eco_prep",
        "meta_org_slice",
        "meta_repro",
        "patho_excise",
        "patho_hosts",
        "patho_field",
    ),
    "l1_flux": ("l1_flux", "l1_visser", "l1_canopy", "l1_ocean_fvm"),
    "l2_dev_weather": ("l2_weather", "l2_somatic_dev", "l2_newborn_dev", "l2_modal_dev"),
    "bookkeeping": (
        "bookkeeping",
        "bk_refresh_env",
        "bk_sort_orgs",
        "bk_phase1_par",
        "bk_phase1_merge",
    ),
    "planet": (
        "planet",
        "planet_weathering",
        "planet_l3_l6_amortized",
        "planet_weathering_amortized",
    ),
}
PROFILE_PHASE_SPANS: dict[str, tuple[str, ...]] = {
    "xpbd": ("xpbd", "xpbd_pass1", "xpbd_merge_sort_flora", "xpbd_pass2", "xpbd_phase5b"),
    "brains": ("brains",),
    "vision": ("vision",),
    "acoustics": ("acoustics",),
    "metabolism_viral": SATURATION_PHASE_SPANS["metabolism_viral"],
    "l1_flux": SATURATION_PHASE_SPANS["l1_flux"],
    "l2_dev_weather": SATURATION_PHASE_SPANS["l2_dev_weather"],
    "bookkeeping": SATURATION_PHASE_SPANS["bookkeeping"],
    "planet": ("planet", "planet_weathering"),
}
SA_TOL_REL = 1e-6


def _require_bool(obj: dict[str, object], key: str, context: str = "") -> bool:
    v = obj.get(key)
    if not isinstance(v, bool):
        prefix = f"{context} " if context else ""
        raise ValueError(f"{prefix}missing or non-bool {key}: {v!r}")
    return v


def _require_int(obj: dict[str, object], key: str, context: str = "") -> int:
    v = obj.get(key)
    if isinstance(v, bool) or not isinstance(v, int):
        prefix = f"{context} " if context else ""
        raise ValueError(f"{prefix}missing or non-int {key}: {v!r}")
    return v


def _require_finite(obj: dict[str, object], key: str, *, gt: float | None = None, ge: float | None = None, context: str = "") -> float:
    v = obj.get(key)
    if not _is_finite_number(v):
        prefix = f"{context} " if context else ""
        raise ValueError(f"{prefix}missing or non-finite {key}: {v!r}")
    fv = float(v)
    if gt is not None and not (fv > gt):
        prefix = f"{context} " if context else ""
        raise ValueError(f"{prefix}{key}={fv!r} must be > {gt}")
    if ge is not None and not (fv >= ge):
        prefix = f"{context} " if context else ""
        raise ValueError(f"{prefix}{key}={fv!r} must be >= {ge}")
    return fv


def _assert_close(actual: float, expected: float, label: str, tol_rel: float = SA_TOL_REL, tol_abs: float = 1e-9) -> None:
    if not math.isfinite(actual) or not math.isfinite(expected):
        raise ValueError(f"non-finite {label}: actual={actual!r}, expected={expected!r}")
    bound = max(tol_abs, tol_rel * max(1.0, abs(expected)))
    if abs(actual - expected) > bound:
        raise ValueError(
            f"inconsistent {label}={actual!r} vs expected {expected:.9g} (diff={abs(actual - expected):.3g} > tol={bound:.3g})"
        )


def _require_finite_value(val: float, label: str) -> float:
    if not math.isfinite(val):
        raise ValueError(f"derived {label} is non-finite: {val!r}")
    return val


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


def write_telemetry_sidecar(out_path: Path, payload: dict[str, object]) -> None:
    telemetry_path = Path(f"{out_path}.telemetry.json")
    telemetry_path.parent.mkdir(parents=True, exist_ok=True)
    telemetry_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _is_finite_number(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def summarize_json(path: Path, mode: str) -> dict[str, object]:
    raw_bytes = path.read_bytes()
    raw_text = raw_bytes.decode("utf-8")
    data = json.loads(raw_text, parse_constant=_reject_json_constant)
    if not isinstance(data, dict):
        raise ValueError(f"expected JSON object, got {type(data).__name__}")
    if mode == "saturation-bench":
        if data.get("saturation_fixture") is not True:
            raise ValueError(f"missing or invalid saturation_fixture: {data.get('saturation_fixture')!r}")
        v_free = _require_int(data, "free_organisms")
        if v_free != 4096:
            raise ValueError(f"invalid free_organisms: {v_free!r} (expected 4096)")
        for k in (
            "post_warmup_free_organisms",
            "min_sample_free_organisms",
            "post_sample_free_organisms",
        ):
            v = _require_int(data, k)
            if v < 4096:
                raise ValueError(f"invalid {k}: {v!r} (expected >= 4096)")
        for k in (
            "sessile_flora",
            "post_warmup_sessile_flora",
            "min_sample_sessile_flora",
            "post_sample_sessile_flora",
        ):
            v = _require_int(data, k)
            if v != 16384:
                raise ValueError(f"invalid {k}: {v!r} (expected 16384)")
        st = _require_int(data, "sample_ticks")
        if st != 64:
            raise ValueError(f"invalid sample_ticks: {st!r} (expected 64)")

        ref_cores = _require_int(data, "reference_cores")
        if ref_cores != FROZEN_REF_CORES:
            raise ValueError(f"invalid reference_cores: {ref_cores!r} (expected {FROZEN_REF_CORES})")
        overrun_max_val = _require_finite(data, "overrun_factor_max", gt=0.0)
        _assert_close(overrun_max_val, FROZEN_OVERRUN_MAX, "overrun_factor_max", tol_rel=0.0, tol_abs=1e-9)
        total_budget_val = _require_finite(data, "total_budget_core_ms", gt=0.0)
        _assert_close(total_budget_val, FROZEN_TOTAL_BUDGET_MS, "total_budget_core_ms", tol_rel=0.0, tol_abs=1e-9)
        tps_min_val = _require_finite(data, "ticks_per_second_min", gt=0.0)
        _assert_close(tps_min_val, FROZEN_TPS_MIN, "ticks_per_second_min", tol_rel=0.0, tol_abs=1e-9)

        w1 = _require_finite(data, "wall_seconds_1core", gt=0.0)
        w8 = _require_finite(data, "wall_seconds_8threads", gt=0.0)
        tps = _require_finite(data, "measured_8thread_saturated_tps", gt=0.0)
        wall_ms = _require_finite(data, "wall_core_ms_per_tick", gt=0.0)
        exp_wall_ms = _require_finite_value(w1 * 1000.0 / 64.0, "exp_wall_ms")
        _assert_close(wall_ms, exp_wall_ms, "wall_core_ms_per_tick")
        wall_derived_8thread_tps = _require_finite_value(64.0 / w8, "wall_derived_8thread_tps")
        _assert_close(tps, wall_derived_8thread_tps, "measured_8thread_saturated_tps vs 64/wall_seconds_8threads")

        planet_l3_l6_ms = _require_finite(data, "planet_l3_l6_amortized_core_ms_per_tick", ge=0.0)
        planet_weathering_ms = _require_finite(data, "planet_weathering_amortized_core_ms_per_tick", ge=0.0)
        measured_total_ms = _require_finite(data, "measured_total_core_ms_per_tick", ge=0.0)
        max_phase_overrun = _require_finite(data, "max_phase_overrun_factor", ge=0.0)
        saturated_ref_tps = _require_finite(data, "saturated_ref_8core_tps", gt=0.0)
        live_tps = _require_finite(data, "live_evolved_ticks_per_second", gt=0.0)

        cad_h = _require_int(data, "patho_host_cadence_ticks")
        cad_f = _require_int(data, "patho_field_cadence_ticks")
        if cad_h != FROZEN_PATHO_HOST_CADENCE or cad_f != FROZEN_PATHO_FIELD_CADENCE:
            raise ValueError(
                f"invalid patho cadence ticks: host={cad_h!r} (expected {FROZEN_PATHO_HOST_CADENCE}), field={cad_f!r} (expected {FROZEN_PATHO_FIELD_CADENCE})"
            )
        planet_weathering_root_idx = _require_finite(data, "planet_weathering_root_index")
        planet_weathering_call_ms = _require_finite(data, "planet_weathering_call_ms", ge=0.0)
        planet_weathering_reps = _require_int(data, "planet_weathering_reps")
        if planet_weathering_reps != FROZEN_WEATHERING_REPS:
            raise ValueError(
                f"invalid planet_weathering_reps: {planet_weathering_reps!r} (expected {FROZEN_WEATHERING_REPS})"
            )
        exp_weathering_amort_ms = _require_finite_value(
            planet_weathering_call_ms / float(FROZEN_WEATHERING_CADENCE_TICKS),
            "exp_weathering_amort_ms",
        )
        _assert_close(
            planet_weathering_ms,
            exp_weathering_amort_ms,
            "planet_weathering_amortized_core_ms_per_tick vs call_ms/1024",
        )
        planet_l3_l6_wall_ms = _require_finite(data, "planet_l3_l6_wall_ms", ge=0.0)
        planet_l3_l6_window_ticks = _require_int(data, "planet_l3_l6_window_ticks")
        if planet_l3_l6_window_ticks != FROZEN_PLANET_WINDOW_TICKS:
            raise ValueError(
                f"invalid planet_l3_l6_window_ticks: {planet_l3_l6_window_ticks!r} (expected {FROZEN_PLANET_WINDOW_TICKS})"
            )
        exp_l3_l6_amort_ms = _require_finite_value(
            planet_l3_l6_wall_ms / float(FROZEN_PROTOCOL_YEAR_TICKS),
            "exp_l3_l6_amort_ms",
        )
        _assert_close(
            planet_l3_l6_ms,
            exp_l3_l6_amort_ms,
            "planet_l3_l6_amortized_core_ms_per_tick vs wall_ms/YEAR",
        )
        planet_l3_l6_geo_years = _require_int(data, "planet_l3_l6_geological_years")
        planet_l3_l6_orb_years = _require_int(data, "planet_l3_l6_orbital_years")
        planet_l3_l6_pending_jobs = _require_int(data, "planet_l3_l6_pending_jobs_after")
        if planet_l3_l6_geo_years < 0 or planet_l3_l6_orb_years < 0 or planet_l3_l6_pending_jobs < 0:
            raise ValueError("negative planet L3-L6 counter")
        planet_l3_l6_cons_ok = _require_bool(data, "planet_l3_l6_conservation_ok")
        geo_l2_flag = _require_bool(data, "geo_l2_weather_refreshed")

        phases = data.get("phases")
        if not isinstance(phases, list) or len(phases) != 9:
            got_n = len(phases) if isinstance(phases, list) else type(phases).__name__
            raise ValueError(f"expected 9 phases for saturation-bench, got {got_n}")
        seen_phases: set[str] = set()
        sum_core_ms = 0.0
        sum_sub_core_ms = 0.0
        max_overrun = 0.0
        recomp_obs_all = True
        recomp_phase_pass = True
        for p in phases:
            if not isinstance(p, dict):
                raise ValueError("each saturation-bench phase entry must be an object")
            pname = p.get("phase")
            if not isinstance(pname, str) or pname not in CANONICAL_PHASE_BUDGETS:
                raise ValueError(f"unexpected phase name in saturation-bench: {pname!r}")
            if pname in seen_phases:
                raise ValueError(f"duplicate phase name in saturation-bench: {pname!r}")
            seen_phases.add(pname)
            ctx = f"phase {pname!r}"
            p_passed = _require_bool(p, "passed", ctx)
            p_cov = _require_bool(p, "coverage_ok", ctx)
            core_ms = _require_finite(p, "measured_core_ms_per_tick", ge=0.0, context=ctx)
            budget = _require_finite(p, "budget_core_ms", gt=0.0, context=ctx)
            overrun = _require_finite(p, "overrun_factor", ge=0.0, context=ctx)
            enter_count = _require_int(p, "enter_count", ctx)
            if enter_count < 0:
                raise ValueError(f"{ctx} negative enter_count: {enter_count!r}")
            raw_sub_spans = p.get("sub_spans")
            if not isinstance(raw_sub_spans, list) or not raw_sub_spans:
                raise ValueError(f"{ctx} missing or empty sub_spans: {raw_sub_spans!r}")
            sub_counts: dict[str, int] = {}
            sub_ms: dict[str, float] = {}
            sub_names: list[str] = []
            sub_ms_sum = 0.0
            sub_cnt_sum = 0
            for ss in raw_sub_spans:
                if not isinstance(ss, dict):
                    raise ValueError(f"{ctx} sub_span entry must be an object")
                sname = ss.get("span")
                if not isinstance(sname, str) or not sname or sname in sub_counts:
                    raise ValueError(f"{ctx} invalid or duplicate sub_span name: {sname!r}")
                scnt = _require_int(ss, "enter_count", f"{ctx} span {sname!r}")
                if scnt < 0:
                    raise ValueError(f"{ctx} span {sname!r} negative enter_count: {scnt!r}")
                sms = _require_finite(ss, "measured_core_ms_per_tick", ge=0.0, context=f"{ctx} span {sname!r}")
                sub_names.append(sname)
                sub_counts[sname] = scnt
                sub_ms[sname] = sms
                sub_cnt_sum += scnt
                sub_ms_sum += sms
            exp_spans = SATURATION_PHASE_SPANS[pname]
            if tuple(sub_names) != exp_spans:
                raise ValueError(
                    f"{ctx} sub_spans {tuple(sub_names)!r} do not match frozen spans {exp_spans!r}"
                )
            if sub_cnt_sum != enter_count:
                raise ValueError(
                    f"{ctx} enter_count={enter_count} disagrees with sum(sub_spans)={sub_cnt_sum}"
                )
            _assert_close(core_ms, sub_ms_sum, f"{ctx} sub_spans measured_core_ms_per_tick sum")
            if pname == "planet":
                if sub_counts["planet_l3_l6_amortized"] != 1:
                    raise ValueError(
                        f"phase 'planet' planet_l3_l6_amortized enter_count={sub_counts['planet_l3_l6_amortized']!r} != 1"
                    )
                if sub_counts["planet_weathering_amortized"] != FROZEN_WEATHERING_REPS:
                    raise ValueError(
                        f"phase 'planet' planet_weathering_amortized enter_count={sub_counts['planet_weathering_amortized']!r} != {FROZEN_WEATHERING_REPS}"
                    )
                _assert_close(
                    sub_ms["planet_l3_l6_amortized"],
                    exp_l3_l6_amort_ms,
                    "phase 'planet' span 'planet_l3_l6_amortized' vs wall_ms/YEAR",
                )
                _assert_close(
                    sub_ms["planet_weathering_amortized"],
                    exp_weathering_amort_ms,
                    "phase 'planet' span 'planet_weathering_amortized' vs call_ms/1024",
                )

            if pname in ("xpbd", "brains", "vision", "acoustics"):
                exp_cov = enter_count == 64
            elif pname == "metabolism_viral":
                exp_cov = (
                    64 % cad_h == 0
                    and 64 % cad_f == 0
                    and sub_counts.get("metabolism") == 64
                    and sub_counts.get("patho_excise") == 8
                    and sub_counts.get("patho_hosts") == 64 // cad_h
                    and sub_counts.get("patho_field") == 64 // cad_f
                )
            elif pname == "l1_flux":
                exp_cov = enter_count == 64 * 2 + 8 * 6
            elif pname == "l2_dev_weather":
                exp_cov = (
                    sub_counts.get("l2_weather") == 1
                    and geo_l2_flag
                    and sub_counts.get("l2_somatic_dev", 0) >= 1
                )
            elif pname == "bookkeeping":
                exp_cov = enter_count == 64 * 5 + 8 * 4
            elif pname == "planet":
                exp_cov = (
                    sub_counts.get("planet") == 64
                    and sub_counts.get("planet_weathering") == 0
                    and planet_weathering_root_idx > 0.0
                    and planet_weathering_call_ms >= 0.0
                    and planet_l3_l6_geo_years > 0
                    and planet_l3_l6_orb_years > 0
                    and planet_l3_l6_cons_ok is True
                    and planet_l3_l6_pending_jobs == 0
                )
            else:
                exp_cov = False
            if p_cov is not exp_cov:
                raise ValueError(
                    f"{ctx} inconsistent coverage_ok={p_cov!r} vs expected {exp_cov!r} (enter_count={enter_count}, sub={sub_counts})"
                )

            exp_budget = CANONICAL_PHASE_BUDGETS[pname]
            _assert_close(budget, exp_budget, f"{ctx} budget_core_ms", tol_rel=0.0, tol_abs=1e-9)
            exp_overrun = _require_finite_value(core_ms / exp_budget, f"{ctx} exp_overrun")
            exp_sub_overrun = _require_finite_value(sub_ms_sum / exp_budget, f"{ctx} exp_sub_overrun")
            _assert_close(overrun, exp_overrun, f"{ctx} overrun_factor")
            eff_overrun = max(overrun, exp_overrun, exp_sub_overrun)
            exp_p_pass = p_cov and (eff_overrun <= FROZEN_OVERRUN_MAX)
            if p_passed is not exp_p_pass:
                raise ValueError(
                    f"{ctx} inconsistent passed={p_passed!r} vs expected {exp_p_pass!r} (coverage_ok={p_cov}, eff_overrun={eff_overrun:.6g})"
                )
            sum_core_ms += core_ms
            sum_sub_core_ms += sub_ms_sum
            if exp_overrun > max_overrun:
                max_overrun = exp_overrun
            recomp_obs_all = recomp_obs_all and p_cov
            recomp_phase_pass = recomp_phase_pass and exp_p_pass

        if seen_phases != set(CANONICAL_PHASE_BUDGETS.keys()):
            raise ValueError(f"incomplete phase set in saturation-bench: {sorted(seen_phases)!r}")

        _assert_close(measured_total_ms, sum_core_ms, "measured_total_core_ms_per_tick")
        _assert_close(max_phase_overrun, max_overrun, "max_phase_overrun_factor")
        exp_ref_tps = _require_finite_value(8000.0 / max(sum_core_ms, 1e-6), "exp_ref_tps")
        _assert_close(saturated_ref_tps, exp_ref_tps, "saturated_ref_8core_tps")

        obs_all_flag = _require_bool(data, "observed_all_phases")
        seeded_viral_flag = _require_bool(data, "seeded_viral_strains_ok")
        hashes_flag = _require_bool(data, "workload_hashes_match")
        audit_flag = _require_bool(data, "world_audit_passed")
        measured_8t_flag = _require_bool(data, "measured_8thread_tps_pass")
        cpu_budget_flag = _require_bool(data, "cpu_budget_pass")
        passed_flag = _require_bool(data, "passed")

        if obs_all_flag is not recomp_obs_all:
            raise ValueError(f"inconsistent observed_all_phases={obs_all_flag!r} vs expected {recomp_obs_all!r}")
        eff_weathering_ms = max(planet_weathering_ms, exp_weathering_amort_ms)
        eff_l3_l6_ms = max(planet_l3_l6_ms, exp_l3_l6_amort_ms)
        wall_derived_total_core_ms = _require_finite_value(
            exp_wall_ms + eff_l3_l6_ms + eff_weathering_ms,
            "wall_derived_total_core_ms",
        )
        eff_total_core_ms = _require_finite_value(
            max(
                measured_total_ms,
                sum_core_ms,
                sum_sub_core_ms,
                wall_ms + eff_l3_l6_ms + eff_weathering_ms,
                wall_derived_total_core_ms,
            ),
            "eff_total_core_ms",
        )
        eff_ref_tps = _require_finite_value(
            min(
                saturated_ref_tps,
                exp_ref_tps,
                _require_finite_value(8000.0 / max(eff_total_core_ms, 1e-6), "eff_ref_tps_from_eff_total"),
            ),
            "eff_ref_tps",
        )
        recomp_total_pass = eff_total_core_ms <= FROZEN_TOTAL_BUDGET_MS
        recomp_measured_8t_pass = (wall_derived_8thread_tps >= FROZEN_TPS_MIN) and (tps >= FROZEN_TPS_MIN)
        if measured_8t_flag is not recomp_measured_8t_pass:
            raise ValueError(
                f"inconsistent measured_8thread_tps_pass={measured_8t_flag!r} vs expected {recomp_measured_8t_pass!r} (wall_derived={wall_derived_8thread_tps:.6f}, tps={tps:.6f})"
            )
        recomp_cpu_pass = (
            seeded_viral_flag
            and geo_l2_flag
            and audit_flag
            and hashes_flag
            and recomp_obs_all
            and recomp_phase_pass
            and recomp_total_pass
            and live_tps >= FROZEN_TPS_MIN
            and eff_ref_tps >= FROZEN_TPS_MIN
        )
        if cpu_budget_flag is not recomp_cpu_pass:
            raise ValueError(
                f"inconsistent cpu_budget_pass={cpu_budget_flag!r} vs expected {recomp_cpu_pass!r}"
            )
        recomp_passed = (
            recomp_cpu_pass
            and recomp_measured_8t_pass
            and live_tps >= FROZEN_TPS_MIN
            and eff_ref_tps >= FROZEN_TPS_MIN
        )
        if passed_flag is not recomp_passed:
            raise ValueError(f"inconsistent passed={passed_flag!r} vs expected {recomp_passed!r}")
    elif mode == "profile-8t":
        w1_ms = _require_finite(data, "wall_1core_ms_per_tick", gt=0.0)
        w8_raw_ms = _require_finite(data, "wall_8thread_raw_ms_per_tick", gt=0.0)
        w8_prof_ms = _require_finite(data, "wall_8thread_prof_ms_per_tick", gt=0.0)
        raw_tps = _require_finite(data, "measured_8thread_raw_tps", gt=0.0)
        prof_tps = _require_finite(data, "measured_8thread_prof_tps", gt=0.0)
        overall_sp = _require_finite(data, "overall_speedup_1t_to_8t", gt=0.0)
        _assert_close(raw_tps, _require_finite_value(1000.0 / w8_raw_ms, "raw_tps"), "measured_8thread_raw_tps vs 1000/wall_8thread_raw_ms_per_tick")
        _assert_close(prof_tps, _require_finite_value(1000.0 / w8_prof_ms, "prof_tps"), "measured_8thread_prof_tps vs 1000/wall_8thread_prof_ms_per_tick")
        _assert_close(overall_sp, _require_finite_value(w1_ms / w8_raw_ms, "overall_sp"), "overall_speedup_1t_to_8t")
        if data.get("workload_hashes_match") is not True:
            raise ValueError(
                f"profile-8t workload_hashes_match must be True, got {data.get('workload_hashes_match')!r}"
            )
        if data.get("world_audit_passed") is not True:
            raise ValueError(
                f"profile-8t world_audit_passed must be True, got {data.get('world_audit_passed')!r}"
            )
        phases = data.get("phases")
        if not isinstance(phases, list) or len(phases) != 9:
            got_n = len(phases) if isinstance(phases, list) else type(phases).__name__
            raise ValueError(f"expected 9 phases for profile-8t, got {got_n}")
        seen_phases: set[str] = set()
        for p in phases:
            if not isinstance(p, dict):
                raise ValueError("each profile-8t phase entry must be an object")
            pname = p.get("phase")
            if not isinstance(pname, str) or pname not in CANONICAL_PHASE_BUDGETS:
                raise ValueError(f"unexpected phase name in profile-8t: {pname!r}")
            if pname in seen_phases:
                raise ValueError(f"duplicate phase name in profile-8t: {pname!r}")
            seen_phases.add(pname)
            ctx = f"profile-8t phase {pname!r}"
            core_1t = _require_finite(p, "core_1t_ms", ge=0.0, context=ctx)
            wall_8t = _require_finite(p, "wall_8t_ms", ge=0.0, context=ctx)
            speedup = _require_finite(p, "speedup", ge=0.0, context=ctx)
            share_pct = _require_finite(p, "share_8t_pct", ge=0.0, context=ctx)
            exp_speedup = _require_finite_value((core_1t / wall_8t) if wall_8t > 1e-9 else 0.0, f"{ctx} exp_speedup")
            exp_share = _require_finite_value(100.0 * wall_8t / max(w8_prof_ms, 1e-9), f"{ctx} exp_share")
            _assert_close(speedup, exp_speedup, f"{ctx} speedup", tol_rel=1e-5, tol_abs=1e-7)
            _assert_close(share_pct, exp_share, f"{ctx} share_8t_pct", tol_rel=1e-5, tol_abs=1e-7)
            raw_sub_spans = p.get("sub_spans")
            if not isinstance(raw_sub_spans, list) or not raw_sub_spans:
                raise ValueError(f"{ctx} missing or non-list sub_spans: {raw_sub_spans!r}")
            sub_names: list[str] = []
            sub_c1t_sum = 0.0
            sub_w8t_sum = 0.0
            for ss in raw_sub_spans:
                if not isinstance(ss, dict):
                    raise ValueError(f"{ctx} sub_span entry must be an object")
                sname = ss.get("span")
                if not isinstance(sname, str) or not sname or sname in sub_names:
                    raise ValueError(f"{ctx} invalid or duplicate sub_span name: {sname!r}")
                sc1 = _require_int(ss, "enter_count_1t", f"{ctx} span {sname!r}")
                sc8 = _require_int(ss, "enter_count_8t", f"{ctx} span {sname!r}")
                if sc1 < 0 or sc8 < 0:
                    raise ValueError(f"{ctx} span {sname!r} negative enter_count: 1t={sc1!r}, 8t={sc8!r}")
                ss_c1t = _require_finite(ss, "core_1t_ms", ge=0.0, context=f"{ctx} span {sname!r}")
                ss_w8t = _require_finite(ss, "wall_8t_ms", ge=0.0, context=f"{ctx} span {sname!r}")
                ss_sp = _require_finite(ss, "speedup", ge=0.0, context=f"{ctx} span {sname!r}")
                ss_sh = _require_finite(ss, "share_8t_pct", ge=0.0, context=f"{ctx} span {sname!r}")
                exp_ss_sp = _require_finite_value((ss_c1t / ss_w8t) if ss_w8t > 1e-9 else 0.0, f"{ctx} span {sname!r} exp_speedup")
                exp_ss_sh = _require_finite_value(100.0 * ss_w8t / max(w8_prof_ms, 1e-9), f"{ctx} span {sname!r} exp_share")
                _assert_close(ss_sp, exp_ss_sp, f"{ctx} span {sname!r} speedup", tol_rel=1e-5, tol_abs=1e-7)
                _assert_close(ss_sh, exp_ss_sh, f"{ctx} span {sname!r} share_8t_pct", tol_rel=1e-5, tol_abs=1e-7)
                sub_names.append(sname)
                sub_c1t_sum += ss_c1t
                sub_w8t_sum += ss_w8t
            exp_spans = PROFILE_PHASE_SPANS[pname]
            if tuple(sub_names) != exp_spans:
                raise ValueError(
                    f"{ctx} sub_spans {tuple(sub_names)!r} do not match frozen spans {exp_spans!r}"
                )
            _assert_close(core_1t, sub_c1t_sum, f"{ctx} sub_spans core_1t_ms sum")
            _assert_close(wall_8t, sub_w8t_sum, f"{ctx} sub_spans wall_8t_ms sum")
        if seen_phases != set(CANONICAL_PHASE_BUDGETS.keys()):
            raise ValueError(f"incomplete phase set in profile-8t: {sorted(seen_phases)!r}")
    keys = (
        "measured_8thread_saturated_tps",
        "measured_8thread_tps_pass",
        "measured_8thread_raw_tps",
        "measured_8thread_prof_tps",
        "host_parallel_saturated_tps",
        "saturated_ref_8core_tps",
        "wall_core_ms_per_tick",
        "wall_1core_ms_per_tick",
        "wall_8thread_raw_ms_per_tick",
        "overall_speedup_1t_to_8t",
        "live_evolved_ticks_per_second",
        "max_phase_overrun_factor",
        "observed_all_phases",
        "seeded_viral_strains_ok",
        "geo_l2_weather_refreshed",
        "workload_hashes_match",
        "world_audit_passed",
        "cpu_budget_pass",
        "passed",
    )
    summary = {k: data[k] for k in keys if k in data}
    if not summary:
        raise ValueError(f"no recognized summary keys in {mode} JSON output")
    if mode == "saturation-bench":
        summary["wall_derived_8thread_tps"] = wall_derived_8thread_tps
        summary["wall_derived_total_core_ms"] = wall_derived_total_core_ms
        summary["recomp_total_core_ms"] = sum_core_ms
        summary["eff_total_core_ms"] = eff_total_core_ms
        summary["eff_ref_8core_tps"] = eff_ref_tps
    summary["payload_sha256"] = hashlib.sha256(raw_bytes).hexdigest()
    return summary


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
        default=80.0,
        help="Min %% Processor Performance required for unthrottled acceptance (0 = disabled; default 80.0)",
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
    attempts_log: list[dict[str, object]] = []
    telemetry_base: dict[str, object] = {
        "exe": str(exe),
        "exe_sha256": sha256_file(exe),
        "out": str(out_path),
        "args": {
            "mode": args.mode,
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
        pre_ac, pre_def, pre_util, pre_perf, pre_freq, wait_rc = wait_for_quiet_ac(
            min_settle_s=settle_s,
            max_wait_s=max(settle_s, args.max_wait),
            defender_max_pct=args.defender_max,
            utility_max_pct=args.utility_max,
            min_perf_pct=args.min_perf_pct,
            allow_battery=allow_battery,
        )
        attempt_rec: dict[str, object] = {
            "attempt": attempt,
            "utc_start": _utc_iso(),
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
        pre_perf_tag = " (idle)" if perf_is_idle(pre_util) else ""
        print(
            f"ATTEMPT {attempt}/{total_attempts} PRE: "
            f"ACLineStatus={pre_ac} MsMpEng={pre_def:.2f}% Utility={pre_util:.2f}% "
            f"Perf={pre_perf:.2f}%{pre_perf_tag} Freq={pre_freq:.0f}MHz",
            flush=True,
        )
        if wait_rc == 3:
            attempt_rec["outcome"] = "BATTERY_DETECTED"
            print("BATTERY_DETECTED", flush=True)
            write_telemetry_sidecar(out_path, {**telemetry_base, "final_verdict": "BATTERY_DETECTED", "exit_code": 3})
            return 3
        if wait_rc == 4:
            attempt_rec["outcome"] = "PRE_CONTENDED_TIMEOUT"
            print("PRE_CONTENDED_TIMEOUT", flush=True)
            write_telemetry_sidecar(out_path, {**telemetry_base, "final_verdict": "PRE_CONTENDED_TIMEOUT", "exit_code": 4})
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
            in_run_perf_samples: list[float] = []
            in_run_def_samples: list[float] = []
            in_run_util_samples: list[float] = []
            with tmp_path.open("wb") as fh:
                with subprocess.Popen(
                    [str(exe), "--out", str(child_dir), args.mode],
                    cwd=str(ROOT),
                    stdout=fh,
                ) as proc:
                    child_handle = int(proc._handle) if win32_ok and getattr(proc, "_handle", None) is not None else None
                    in_run_sess = None
                    if win32_ok:
                        try:
                            in_run_sess = _PdhSession()
                            if not in_run_sess.collect():
                                in_run_sess.close()
                                in_run_sess = None
                        except Exception:
                            if in_run_sess is not None:
                                in_run_sess.close()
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
                                if (
                                    not in_run_perf_samples
                                    or not in_run_def_samples
                                    or not in_run_util_samples
                                ):
                                    _sample_in_run()
                                break
                            except subprocess.TimeoutExpired:
                                _sample_in_run()
                    finally:
                        if in_run_sess is not None:
                            in_run_sess.close()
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
            print(
                f"ATTEMPT {attempt}/{total_attempts} POST: "
                f"rc={child_rc} bytes={payload_path.stat().st_size} "
                f"ACLineStatus={post_ac} BgCPU={bg_cpu_pct:.2f}% {in_run_str} {' '.join(win_strs)}",
                flush=True,
            )
            if child_rc != 0:
                attempt_rec["outcome"] = "CHILD_FAILED"
                write_telemetry_sidecar(out_path, {**telemetry_base, "final_verdict": "CHILD_FAILED", "exit_code": child_rc})
                return child_rc
            if post_ac == 0 and not allow_battery:
                attempt_rec["outcome"] = "BATTERY_TRANSITION_DURING_RUN"
                print("BATTERY_TRANSITION_DURING_RUN", flush=True)
                write_telemetry_sidecar(out_path, {**telemetry_base, "final_verdict": "BATTERY_TRANSITION_DURING_RUN", "exit_code": 3})
                return 3

            try:
                summary = summarize_json(payload_path, args.mode)
            except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
                attempt_rec["outcome"] = "INVALID_JSON"
                attempt_rec["error"] = str(exc)
                print(f"ERROR: invalid JSON output from {args.mode}: {exc}", file=sys.stderr, flush=True)
                write_telemetry_sidecar(out_path, {**telemetry_base, "final_verdict": "INVALID_JSON", "exit_code": 1})
                return 1
            attempt_rec["payload_sha256"] = summary.get("payload_sha256")
            attempt_rec["summary"] = summary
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
            in_run_perf_ok = (
                (not win32_ok)
                or args.min_perf_pct <= 0.0
                or (len(in_run_perf_samples) > 0 and in_run_perf_mean >= args.min_perf_pct)
            )
            in_run_def_ok = (
                (not win32_ok)
                or args.defender_max <= 0.0
                or (len(in_run_def_samples) > 0 and defender_is_ok(in_run_def_max, args.defender_max))
            )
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
            if (
                post_ac_ok
                and post_bg_ok
                and post_def_ok
                and post_util_ok
                and post_perf_ok
                and in_run_perf_ok
                and in_run_def_ok
            ):
                payload_path.replace(out_path)
                if args.mode == "saturation-bench" and not (
                    summary.get("passed") is True
                    and summary.get("cpu_budget_pass") is True
                    and summary.get("measured_8thread_tps_pass") is True
                    and summary.get("observed_all_phases") is True
                    and summary.get("seeded_viral_strains_ok") is True
                    and summary.get("geo_l2_weather_refreshed") is True
                    and summary.get("workload_hashes_match") is True
                    and summary.get("world_audit_passed") is True
                    and float(summary.get("measured_8thread_saturated_tps") or 0.0) >= FROZEN_TPS_MIN
                    and float(summary.get("wall_derived_8thread_tps") or 0.0) >= FROZEN_TPS_MIN
                    and float(summary.get("wall_derived_total_core_ms") or float("inf")) <= FROZEN_TOTAL_BUDGET_MS
                    and float(summary.get("recomp_total_core_ms") or float("inf")) <= FROZEN_TOTAL_BUDGET_MS
                    and float(summary.get("eff_total_core_ms") or float("inf")) <= FROZEN_TOTAL_BUDGET_MS
                    and float(summary.get("eff_ref_8core_tps") or 0.0) >= FROZEN_TPS_MIN
                    and float(summary.get("live_evolved_ticks_per_second") or 0.0) >= FROZEN_TPS_MIN
                    and float(summary.get("saturated_ref_8core_tps") or 0.0) >= FROZEN_TPS_MIN
                ):
                    attempt_rec["outcome"] = "BENCH_GATE_FAILED"
                    attempt_rec["reasons"] = []
                    print(f"BENCH_GATE_FAILED: wrote {out_path}", flush=True)
                    write_telemetry_sidecar(
                        out_path,
                        {
                            **telemetry_base,
                            "payload_sha256": summary.get("payload_sha256"),
                            "final_verdict": "BENCH_GATE_FAILED",
                            "exit_code": 5,
                        },
                    )
                    return 5
                attempt_rec["outcome"] = "CLEAN_OK"
                attempt_rec["reasons"] = []
                print(f"CLEAN_OK: wrote {out_path}", flush=True)
                write_telemetry_sidecar(
                    out_path,
                    {
                        **telemetry_base,
                        "payload_sha256": summary.get("payload_sha256"),
                        "final_verdict": "CLEAN_OK",
                        "exit_code": 0,
                    },
                )
                return 0

            reasons = []
            if not post_ac_ok:
                reasons.append(f"ACLineStatus=unknown ({post_ac})")
            if not in_run_perf_ok:
                if not in_run_perf_samples:
                    reasons.append("InRunPerf=unavailable (n=0)")
                else:
                    reasons.append(
                        f"InRunPerfMean={in_run_perf_mean:.2f}% < {args.min_perf_pct:.6g}%"
                    )
            if not in_run_def_ok:
                if not in_run_def_samples:
                    reasons.append("InRunDef=unavailable (n=0)")
                else:
                    reasons.append(
                        f"InRunDefMax={in_run_def_max:.2f}% > {args.defender_max:.6g}%"
                    )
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
            attempt_rec["outcome"] = "POST_CONTENDED"
            attempt_rec["reasons"] = reasons
            attempt_rec["contended_path"] = str(contended_path)
            print(
                f"POST_CONTENDED ({'; '.join(reasons)}), saved {contended_path}",
                flush=True,
            )

    print("EXHAUSTED_RETRIES_CONTENDED", flush=True)
    write_telemetry_sidecar(out_path, {**telemetry_base, "final_verdict": "EXHAUSTED_RETRIES_CONTENDED", "exit_code": 4})
    return 4


if __name__ == "__main__":
    raise SystemExit(main())
