"""Evaluate Gates 1-3 strictly against frozen verification/gates.toml, and list Gates 4 and 5.
Conjunctive within and across gates; missing or failed evidence fails closed: a check whose
evidence is absent or incomplete is reported as unverified and never counts as passed."""
import argparse
import json
import math
import subprocess
import sys
import tomllib
from pathlib import Path
import numpy as np
from scipy import signal, stats
import diptest
from sklearn.cluster import HDBSCAN
from blake3 import blake3

ROOT = Path(__file__).resolve().parents[1]
FROZEN = "b04c382b83ccf0bbb3de93e2c1bc5d8646718d8b6de6369f88756cb0917e11fc"

# verification/tests/shaders.rs. The last one is ignored unless it is asked for, so its line in
# tests.log shows whether glslangValidator ran.
SHADER_TESTS = (
    "every_shader_program_of_the_client_is_valid",
    "a_fault_in_any_client_shader_is_found",
    "broken_shaders_are_refused",
    "wgsl_is_validated",
)
GLSLANG_TEST = "glslang_accepts_every_program_unchanged"


class MissingEvidence(Exception):
    """Evidence that a check needs is not there; the text says what."""


# What reading a file raises when it lacks a value or holds one of another kind.
INCOMPLETE = (LookupError, TypeError, ValueError, AttributeError, ArithmeticError, StopIteration)


class Absent:
    """Stands for a missing file or a value derived from one; any use of it raises MissingEvidence."""

    def __init__(self, reason):
        self.reason = reason

    def _raise(self, *_, **__):
        raise MissingEvidence(self.reason)

    __getitem__ = __iter__ = __len__ = __contains__ = __bool__ = _raise
    __lt__ = __le__ = __gt__ = __ge__ = _raise

    def __getattr__(self, _):
        raise MissingEvidence(self.reason)


def read(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def evidence(folder: Path, name: str):
    p = folder / name
    if not p.exists():
        return Absent(f"missing: {name}")
    try:
        return read(p)
    except (OSError, ValueError) as e:  # cut short, for instance
        return Absent(f"unreadable: {name}: {type(e).__name__}: {e}")


def changed_since(commit, files):
    """Whether any of `files` differs from `commit`; MissingEvidence if that cannot be told."""
    if not isinstance(commit, str) or not commit:
        raise MissingEvidence("the evidence does not name its commit")
    cmd = ["git", "-C", str(ROOT), "diff", "--quiet", commit, "--", *files]
    try:
        code = subprocess.run(cmd, capture_output=True).returncode
    except OSError as e:
        raise MissingEvidence(f"git cannot be run: {e}") from e
    if code not in (0, 1):
        raise MissingEvidence(f"commit {commit} of the evidence is not in this repository")
    return code == 1


def derive(fn, *args):
    """`fn(*args)`, or an Absent value when it needs evidence that is not there."""
    try:
        return fn(*args)
    except MissingEvidence as e:
        return Absent(str(e))
    except INCOMPLETE as e:
        return Absent(f"incomplete evidence: {type(e).__name__}: {e}")


def known(value):
    """For the metrics files: null instead of a value that could not be computed."""
    if isinstance(value, dict):
        return {k: known(v) for k, v in value.items()}
    return None if isinstance(value, Absent) else value


def save(p: Path, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(p)


def ratio(a, b):
    return float(a / b) if b != 0 else None


def planetary(d):
    yy = d["samples"]
    last = yy[len(yy) // 5 :]
    x = np.array([q["ice_umol"] for q in last], dtype=float)
    orbital_step = last[1]["orbital_year"] - last[0]["orbital_year"]
    hz, power = signal.periodogram(x, fs=1.0 / orbital_step, window="hann", detrend="linear")
    peaks = {}
    for period in [23000, 41000]:
        k = int(np.argmin(np.abs(hz - 1.0 / period)))
        background = np.r_[power[max(1, k - 24) : max(1, k - 3)], power[k + 4 : k + 25]]
        center = int(np.argmax(power[max(0, k - 1) : k + 2])) + max(0, k - 1)
        prominence = ratio(power[center], np.median(background)) if len(background) else None
        is_interior = (
            0 < center < len(power) - 1
            and power[center] > max(power[center - 1], power[center + 1])
            and np.ptp(x) > 0
        )
        peaks[str(period)] = {
            "power_relative_to_local_median": prominence,
            "period_orbital_years": float(1.0 / hz[center]) if hz[center] > 0 else None,
            "interior_peak": bool(is_interior),
        }
    stat, p_val = diptest.diptest(np.array(d["final_elevations_m"], dtype=float))
    area, length = np.array(d["mouth_area_length_m"], dtype=float).T
    fit = stats.linregress(np.log(area), np.log(length))
    return {
        "years": d["model_years"],
        "geological_years": d["geologic_years"],
        "orbital_years": d["orbital_years"],
        "assembly_breakup_crossings": len(d["crossing_pairs"]),
        "young_oceanic_area_fraction": d["young_oceanic_area_fraction"],
        "dip": float(stat),
        "dip_p": float(p_val),
        "hack_h": float(fit.slope),
        "hack_r_squared": float(fit.rvalue ** 2),
        "river_mouths": int(len(area)),
        "ice_spectrum": peaks,
        "post_transient_model_years": len(last),
        "nonzero_annual_ice_after_transient": int(np.count_nonzero(x)),
        "atomic_drift": d["atomic_drift"],
        "wall_seconds": d["wall_seconds"],
    }


def impact_lip(e):
    series = {k: v["series"] for k, v in e["cataclysm"].items()}
    c, i, l = [series[k] for k in ["control", "impact", "lip"]]

    def npp(a, b):
        return (b["gross_fixed"] - a["gross_fixed"]) - (
            b["autotrophic_respired"] - a["autotrophic_respired"]
        )

    end = next(j for j, q in enumerate(i) if q["tick"] - i[0]["tick"] >= 16384)
    early = ratio(npp(i[0], i[end]), npp(c[0], c[end])) if npp(c[0], c[end]) > 0 else None
    late = ratio(npp(i[-9], i[-1]), npp(c[-9], c[-1])) if npp(c[-9], c[-1]) > 0 else None
    dt = np.array([p["temperature_k"] - q["temperature_k"] for p, q in zip(l, c)])
    return {
        "impact": {
            "npp_ratio_first_day": early,
            "npp_ratio_last_day": late,
            "npp_umol_first_day": [npp(i[0], i[end]), npp(c[0], c[end])],
            "npp_umol_last_day": [npp(i[-9], i[-1]), npp(c[-9], c[-1])],
            "dust_tau_last_day_start": i[-9]["dust_tau"],
            "end_ir_umol": i[-1]["ir_sediment"],
            "cumulative_excess_deaths": i[-1]["deaths"] - c[-1]["deaths"],
            "max_absolute_par_error": max(
                abs(q["par"] - math.exp(-q["dust_tau"] / 0.7)) for q in i
            ),
        },
        "lip": {
            "minimum_delta_temperature_k": float(np.min(dt)),
            "final_delta_temperature_k": float(dt[-1]),
            "peak_sulfate_tau": float(max(p["sulfate_tau"] for p in l)),
            "final_delta_air_co2": int(l[-1]["co2_air"] - c[-1]["co2_air"]),
            "final_delta_air_o2": int(l[-1]["o2_air"] - c[-1]["o2_air"]),
            "final_delta_calcite_saturation": float(l[-1]["omega_proxy"] - c[-1]["omega_proxy"]),
            "final_delta_biomass": int(l[-1]["biomass"] - c[-1]["biomass"]),
        },
    }


def cluster_traits_hdbscan(traits_list):
    arr = np.array(traits_list, dtype=float)
    if arr.ndim != 2 or arr.shape[0] < 10:
        return {"cluster_count": 0, "noise_fraction": 1.0, "n_samples": int(len(arr))}
    std = np.std(arr, axis=0)
    keep = std > 1e-9
    if not np.any(keep):
        return {"cluster_count": 0, "noise_fraction": 1.0, "n_samples": int(arr.shape[0])}
    z = (arr[:, keep] - np.mean(arr[:, keep], axis=0)) / std[keep]
    min_cs = max(5, min(20, arr.shape[0] // 25))
    model = HDBSCAN(min_cluster_size=min_cs, min_samples=max(3, min_cs // 2))
    labels = model.fit_predict(z)
    clusters = sorted({int(x) for x in labels if x >= 0})
    noise_frac = float(np.mean(labels == -1))
    return {
        "cluster_count": len(clusters),
        "cluster_sizes": [int(np.sum(labels == c)) for c in clusters],
        "noise_fraction": noise_frac,
        "n_samples": int(arr.shape[0]),
    }


def _is_nonneg_int(v):
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def _is_finite_nonneg_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) and float(v) >= 0.0


def _parse_int_list_8(vals):
    if not isinstance(vals, list) or len(vals) != 8:
        return None
    out = []
    for x in vals:
        if isinstance(x, bool):
            return None
        if isinstance(x, int):
            out.append(x)
        elif isinstance(x, str):
            try:
                out.append(int(x))
            except ValueError:
                return None
        else:
            return None
    return out


def _validate_viral_fork(label, fork, ticks, expected_immune_enabled, errors, initial_active=None):
    if not isinstance(fork, dict):
        errors.append(f"{label}: fork missing or not dict")
        return
    if fork.get("immune_enabled") is not expected_immune_enabled:
        errors.append(
            f"{label}: immune_enabled={fork.get('immune_enabled')!r} != {expected_immune_enabled!r}"
        )
    st = fork.get("start_tick")
    et = fork.get("end_tick")
    if not (_is_nonneg_int(st) and _is_nonneg_int(et)):
        errors.append(f"{label}: invalid start_tick={st!r} or end_tick={et!r}")
    elif _is_nonneg_int(ticks) and ticks > 0 and (et < st or (et - st) != ticks):
        errors.append(f"{label}: interval end_tick-start_tick={et - st} != ticks={ticks}")

    for k in (
        "extinction_transitions",
        "reappearances",
        "final_population",
        "final_infected_hosts",
        "final_live_infected_hosts",
        "final_dormant_infected_spores",
        "final_viral_mass_umol",
        "final_extant_viral_strains",
    ):
        if not _is_nonneg_int(fork.get(k)):
            errors.append(f"{label}: missing or invalid {k}={fork.get(k)!r}")

    f_pop = fork.get("final_population")
    f_inf = fork.get("final_infected_hosts")
    f_live = fork.get("final_live_infected_hosts")
    f_dorm = fork.get("final_dormant_infected_spores")
    f_vmass = fork.get("final_viral_mass_umol")
    f_strains = fork.get("final_extant_viral_strains")
    if _is_nonneg_int(f_pop) and _is_nonneg_int(f_inf) and _is_nonneg_int(f_live):
        if f_inf != f_live or f_inf > f_pop:
            errors.append(
                f"{label}: invalid final host counts infected={f_inf} live_infected={f_live} pop={f_pop}"
            )
    if _is_nonneg_int(f_live) and _is_nonneg_int(f_dorm) and _is_nonneg_int(f_vmass) and _is_nonneg_int(f_strains):
        if (f_live > 0 or f_dorm > 0 or f_strains > 0) and f_vmass == 0:
            errors.append(f"{label}: nonzero terminal viral hosts/strains with final_viral_mass_umol=0")

    lin_subs = fork.get("lineage_substitutions")
    lin_subs_ok = isinstance(lin_subs, list) and all(
        isinstance(row, (list, tuple))
        and len(row) == 2
        and all(_is_nonneg_int(x) for x in row)
        and (row[0] + row[1] > 0)
        for row in lin_subs
    )
    if not lin_subs_ok:
        errors.append(f"{label}: invalid lineage_substitutions")

    omega_sum = fork.get("omega_summary")
    if not isinstance(omega_sum, dict) or not _is_finite_nonneg_num(omega_sum.get("weighted_omega")):
        errors.append(f"{label}: missing or invalid omega_summary.weighted_omega={omega_sum!r}")
    else:
        for ok_k in ("extant_count", "total_key_subs", "total_neutral_subs"):
            if not _is_nonneg_int(omega_sum.get(ok_k)):
                errors.append(f"{label}: missing or invalid omega_summary.{ok_k}={omega_sum.get(ok_k)!r}")
        if (
            lin_subs_ok
            and _is_nonneg_int(omega_sum.get("extant_count"))
            and _is_nonneg_int(omega_sum.get("total_key_subs"))
            and _is_nonneg_int(omega_sum.get("total_neutral_subs"))
        ):
            ext_cnt = omega_sum["extant_count"]
            sum_k = sum(r[0] for r in lin_subs)
            sum_n = sum(r[1] for r in lin_subs)
            t_k = omega_sum["total_key_subs"]
            t_n = omega_sum["total_neutral_subs"]
            w_om = float(omega_sum["weighted_omega"])
            if sum_k != t_k or sum_n != t_n:
                errors.append(
                    f"{label}: omega_summary totals ({t_k},{t_n}) != lineage_substitutions sum ({sum_k},{sum_n})"
                )
            if ext_cnt < len(lin_subs):
                errors.append(f"{label}: omega_summary.extant_count={ext_cnt} < len(lineage_substitutions)={len(lin_subs)}")
            if _is_nonneg_int(f_strains) and ext_cnt != f_strains:
                errors.append(f"{label}: omega_summary.extant_count={ext_cnt} != final_extant_viral_strains={f_strains}")
            if t_k == 0:
                if w_om != 0.0:
                    errors.append(f"{label}: total_key_subs=0 requires exact weighted_omega=0.0, got {w_om}")
            elif t_n == 0:
                if w_om < float(t_k) - 1e-9:
                    errors.append(f"{label}: total_neutral_subs=0 requires weighted_omega>={t_k}, got {w_om}")
            else:
                ratios = [r[0] / r[1] for r in lin_subs if r[1] > 0]
                has_pure_key = any(r[0] > 0 and r[1] == 0 for r in lin_subs)
                if w_om <= 0.0:
                    errors.append(f"{label}: positive total_key_subs requires weighted_omega > 0, got {w_om}")
                if ratios and w_om < min(ratios) - 1e-9:
                    errors.append(f"{label}: weighted_omega={w_om} < min(k/n)={min(ratios)}")
                if ratios and not has_pure_key and w_om > max(ratios) + 1e-9:
                    errors.append(f"{label}: weighted_omega={w_om} > max(k/n)={max(ratios)}")

    if _parse_int_list_8(fork.get("atomic_drift")) is None:
        errors.append(f"{label}: invalid atomic_drift={fork.get('atomic_drift')!r}")

    eps = fork.get("viral_persistence_episodes")
    pticks = fork.get("persistence_ticks")
    if not _is_nonneg_int(pticks):
        errors.append(f"{label}: invalid persistence_ticks={pticks!r}")
    valid_eps = None
    if not isinstance(eps, list):
        errors.append(f"{label}: missing or non-list viral_persistence_episodes")
    else:
        prev_end = None
        ep_lens = []
        parsed_eps = []
        ep_bad = False
        for idx, ep in enumerate(eps):
            if (
                not isinstance(ep, (list, tuple))
                or len(ep) != 3
                or not all(_is_nonneg_int(x) for x in ep)
            ):
                errors.append(f"{label}: invalid episode[{idx}]={ep!r}")
                ep_bad = True
                continue
            start, end, length = ep
            if start < 1 or start > end or (_is_nonneg_int(ticks) and ticks > 0 and end > ticks):
                errors.append(f"{label}: episode[{idx}] out of bounds {ep!r} ticks={ticks!r}")
                ep_bad = True
            if length != end - start + 1:
                errors.append(f"{label}: episode[{idx}] length mismatch {ep!r}")
                ep_bad = True
            if prev_end is not None and not (prev_end + 1 < start):
                errors.append(f"{label}: episode[{idx}] overlaps/touches prev_end={prev_end} ep={ep!r}")
                ep_bad = True
            prev_end = end
            ep_lens.append(length)
            parsed_eps.append((start, end))
        if not ep_bad:
            valid_eps = parsed_eps
        if _is_nonneg_int(pticks):
            max_len = max(ep_lens) if ep_lens else 0
            if max_len != pticks:
                errors.append(f"{label}: episode max {max_len} != persistence_ticks {pticks}")

    if valid_eps is not None and _is_nonneg_int(ticks):
        ext = fork.get("extinction_transitions")
        reapp = fork.get("reappearances")
        if _is_nonneg_int(ext) and _is_nonneg_int(reapp):
            m = len(valid_eps)
            if m == 0:
                if reapp != 0:
                    errors.append(f"{label}: 0 episodes requires reappearances=0, got {reapp}")
                allowed_ext = (1,) if initial_active is True else (0, 1)
                if ext not in allowed_ext:
                    errors.append(
                        f"{label}: 0 episodes requires extinction_transitions in {allowed_ext}, got {ext}"
                    )
            else:
                starts_at_1 = valid_eps[0][0] == 1
                ends_at_T = valid_eps[-1][1] == ticks
                base_ext = (m - 1) if ends_at_T else m
                base_reapp = m - 1
                if starts_at_1:
                    if ext != base_ext:
                        errors.append(
                            f"{label}: episode topology starting at step 1 requires extinction_transitions={base_ext}, got {ext}"
                        )
                    if reapp != base_reapp:
                        errors.append(
                            f"{label}: episode topology starting at step 1 requires reappearances={base_reapp}, got {reapp}"
                        )
                else:
                    t0_ext = ext - base_ext
                    t0_reapp = reapp - base_reapp
                    allowed_b0 = (1,) if initial_active is True else (0, 1)
                    if t0_ext != t0_reapp or t0_ext not in allowed_b0:
                        errors.append(
                            f"{label}: delayed episode topology requires (ext-{base_ext}, reapp-{base_reapp}) equal and in {allowed_b0}, got ({t0_ext},{t0_reapp})"
                        )
        if _is_nonneg_int(f_live) and _is_nonneg_int(f_dorm) and _is_nonneg_int(f_vmass):
            term_in_ep = any(a <= ticks <= b for a, b in valid_eps)
            term_has_virus = (f_live > 0) or (f_dorm > 0) or (f_vmass > 0)
            if term_in_ep != term_has_virus:
                errors.append(
                    f"{label}: terminal step={ticks} episode_active={term_in_ep} contradicts terminal virus state (live={f_live}, dorm={f_dorm}, mass={f_vmass})"
                )

    series = fork.get("series")
    if not isinstance(series, list) or len(series) == 0:
        errors.append(f"{label}: missing or empty series")
    else:
        prev_step = 0
        last_pt = None
        for idx, pt in enumerate(series):
            if not isinstance(pt, dict):
                errors.append(f"{label}: series[{idx}] not dict")
                continue
            last_pt = pt
            p_step = pt.get("step")
            p_tick = pt.get("tick")
            if not (_is_nonneg_int(p_step) and p_step > 0) or p_step <= prev_step or (
                _is_nonneg_int(ticks) and ticks > 0 and p_step > ticks
            ):
                errors.append(f"{label}: series[{idx}] invalid or non-increasing step={p_step!r}")
            else:
                prev_step = p_step
                if not _is_nonneg_int(p_tick) or (_is_nonneg_int(st) and p_tick != st + p_step):
                    errors.append(f"{label}: series[{idx}] tick={p_tick!r} != start_tick+step={st!r}+{p_step!r}")
            p_pop = pt.get("population")
            p_inf = pt.get("infected_hosts")
            p_dorm = pt.get("dormant_infected_spores")
            p_vmass = pt.get("viral_mass_umol")
            p_str = pt.get("extant_viral_strains")
            if not (
                _is_nonneg_int(p_pop)
                and _is_nonneg_int(p_inf)
                and _is_nonneg_int(p_dorm)
                and _is_nonneg_int(p_vmass)
                and _is_nonneg_int(p_str)
            ):
                errors.append(
                    f"{label}: series[{idx}] invalid population={p_pop!r} infected={p_inf!r} dormant={p_dorm!r} mass={p_vmass!r} strains={p_str!r}"
                )
            else:
                if p_inf > p_pop:
                    errors.append(f"{label}: series[{idx}] infected_hosts={p_inf} > population={p_pop}")
                if (p_inf > 0 or p_dorm > 0 or p_str > 0) and p_vmass == 0:
                    errors.append(f"{label}: series[{idx}] nonzero viral state with viral_mass_umol=0")
                if valid_eps is not None and _is_nonneg_int(p_step):
                    in_ep = any(a <= p_step <= b for a, b in valid_eps)
                    if in_ep != (p_vmass > 0):
                        errors.append(
                            f"{label}: series[{idx}] step={p_step} episode_active={in_ep} contradicts viral_mass_umol={p_vmass}"
                        )
        if _is_nonneg_int(ticks) and ticks > 0 and isinstance(last_pt, dict):
            if last_pt.get("step") != ticks:
                errors.append(f"{label}: series final step={last_pt.get('step')!r} != ticks={ticks}")
            if _is_nonneg_int(et) and last_pt.get("tick") != et:
                errors.append(f"{label}: series final tick={last_pt.get('tick')!r} != end_tick={et}")
            for s_k, f_k in (
                ("population", "final_population"),
                ("infected_hosts", "final_live_infected_hosts"),
                ("dormant_infected_spores", "final_dormant_infected_spores"),
                ("viral_mass_umol", "final_viral_mass_umol"),
                ("extant_viral_strains", "final_extant_viral_strains"),
            ):
                if _is_nonneg_int(last_pt.get(s_k)) and _is_nonneg_int(fork.get(f_k)) and last_pt[s_k] != fork[f_k]:
                    errors.append(f"{label}: final sample {s_k}={last_pt[s_k]} != {f_k}={fork[f_k]}")


def viral_bootstrap_omega(viral, gate2c_cfg=None, expected_start_tick=None):
    schema_errors = []
    if not isinstance(viral, dict):
        schema_errors.append("viral report is not dict")
        viral = {}
    required_ticks = int(gate2c_cfg["ticks"]) if gate2c_cfg and "ticks" in gate2c_cfg else 60000
    trigger_prev = (
        float(gate2c_cfg["natural_prevalence_trigger"])
        if gate2c_cfg and "natural_prevalence_trigger" in gate2c_cfg
        else 0.05
    )

    ticks = viral.get("ticks")
    if not (_is_nonneg_int(ticks) and ticks >= required_ticks):
        schema_errors.append(f"invalid or undersized ticks={ticks!r} (min={required_ticks})")
    i_pop = viral.get("initial_live_population")
    i_inf = viral.get("initial_live_infected_hosts")
    i_dorm = viral.get("initial_dormant_infected_spores")
    for k, v in (
        ("initial_live_population", i_pop),
        ("initial_live_infected_hosts", i_inf),
        ("initial_dormant_infected_spores", i_dorm),
    ):
        if not _is_nonneg_int(v):
            schema_errors.append(f"missing or invalid {k}={v!r}")
    if _is_nonneg_int(i_pop) and _is_nonneg_int(i_inf):
        if i_inf > i_pop:
            schema_errors.append(
                f"initial_live_infected_hosts={i_inf} > initial_live_population={i_pop}"
            )
        expected_prev = (i_inf / i_pop) if i_pop > 0 else 0.0
    else:
        expected_prev = None

    nat_prev = viral.get("natural_prevalence_at_200k")
    if not _is_finite_nonneg_num(nat_prev):
        schema_errors.append(f"missing or invalid natural_prevalence_at_200k={nat_prev!r}")
    elif expected_prev is not None and abs(float(nat_prev) - expected_prev) > 1e-9:
        schema_errors.append(
            f"natural_prevalence_at_200k={nat_prev!r} != initial_live ratio {expected_prev:.12g}"
        )

    seeded_flag = viral.get("seeded_by_de_novo_excision")
    if not isinstance(seeded_flag, bool):
        schema_errors.append(f"missing or invalid seeded_by_de_novo_excision={seeded_flag!r}")
    elif expected_prev is not None:
        expected_seeded = expected_prev < trigger_prev
        if seeded_flag is not expected_seeded:
            schema_errors.append(
                f"seeded_by_de_novo_excision={seeded_flag} contradicts live prev={expected_prev:.6g} vs trigger={trigger_prev}"
            )

    seeded_ids = viral.get("seeded_strain_ids")
    if not isinstance(seeded_ids, list) or any(not (_is_nonneg_int(s) and s > 0) for s in seeded_ids):
        schema_errors.append(f"missing or invalid seeded_strain_ids={seeded_ids!r}")
    elif isinstance(seeded_flag, bool):
        if seeded_flag and not (1 <= len(seeded_ids) <= 3):
            schema_errors.append(f"seeded_by_de_novo_excision=True requires 1..=3 strains, got {seeded_ids!r}")
        if not seeded_flag and len(seeded_ids) != 0:
            schema_errors.append(f"seeded_by_de_novo_excision=False requires [], got {seeded_ids!r}")

    if not (_is_nonneg_int(expected_start_tick) and expected_start_tick >= 200000):
        schema_errors.append(
            f"missing or invalid canonical checkpoint tick expected_start_tick={expected_start_tick!r}"
        )

    initial_active = (
        True
        if (isinstance(seeded_flag, bool) and seeded_flag)
        or (_is_nonneg_int(i_inf) and i_inf > 0)
        or (_is_nonneg_int(i_dorm) and i_dorm > 0)
        else None
    )
    _validate_viral_fork("immune_on", viral.get("immune_on"), ticks, True, schema_errors, initial_active)
    _validate_viral_fork("immune_off", viral.get("immune_off"), ticks, False, schema_errors, initial_active)

    on = viral.get("immune_on") if isinstance(viral.get("immune_on"), dict) else {}
    off = viral.get("immune_off") if isinstance(viral.get("immune_off"), dict) else {}
    on_st = on.get("start_tick")
    off_st = off.get("start_tick")
    if _is_nonneg_int(on_st) and _is_nonneg_int(off_st):
        if on_st != off_st:
            schema_errors.append(f"fork origin mismatch immune_on.start_tick={on_st} != immune_off.start_tick={off_st}")
        if on_st < 200000 or off_st < 200000:
            schema_errors.append(f"fork start_tick below canonical Gate 2A horizon 200000: on={on_st} off={off_st}")
        if _is_nonneg_int(expected_start_tick) and (on_st != expected_start_tick or off_st != expected_start_tick):
            schema_errors.append(
                f"fork start_tick ({on_st},{off_st}) != canonical checkpoint tick {expected_start_tick}"
            )
    on_subs_raw = on.get("lineage_substitutions")
    off_subs_raw = off.get("lineage_substitutions")
    valid_subs = lambda rows: isinstance(rows, list) and all(
        isinstance(r, (list, tuple)) and len(r) == 2 and all(_is_nonneg_int(x) for x in r)
        for r in rows
    )
    on_subs = (
        np.array(on_subs_raw, dtype=float)
        if valid_subs(on_subs_raw) and len(on_subs_raw)
        else np.empty((0, 2), dtype=float)
    )
    off_subs = (
        np.array(off_subs_raw, dtype=float)
        if valid_subs(off_subs_raw) and len(off_subs_raw)
        else np.empty((0, 2), dtype=float)
    )
    on_om = on.get("omega_summary") if isinstance(on.get("omega_summary"), dict) else {}
    off_om = off.get("omega_summary") if isinstance(off.get("omega_summary"), dict) else {}
    w_on = float(on_om["weighted_omega"]) if _is_finite_nonneg_num(on_om.get("weighted_omega")) else 0.0
    w_off = float(off_om["weighted_omega"]) if _is_finite_nonneg_num(off_om.get("weighted_omega")) else 0.0

    def boot_omega(arr, rng, reps=4000):
        n = len(arr)
        idx = rng.integers(0, n, size=(reps, n))
        samp = arr[idx]
        k_sum = samp[:, :, 0].sum(axis=1)
        n_sum = samp[:, :, 1].sum(axis=1)
        return (k_sum + 0.5) / (n_sum + 0.5)

    p_val = None
    if len(on_subs) >= 5 and len(off_subs) >= 5:
        rng = np.random.default_rng(20261126)
        b_on = boot_omega(on_subs, rng)
        b_off = boot_omega(off_subs, rng)
        # One-sided bootstrap p-value for H0: omega_epi(on) <= omega_epi(off)
        p_val = float(np.mean(b_on <= b_off))

    pt_on = int(on["persistence_ticks"]) if _is_nonneg_int(on.get("persistence_ticks")) else 0
    pt_off = int(off["persistence_ticks"]) if _is_nonneg_int(off.get("persistence_ticks")) else 0
    on_drift = _parse_int_list_8(on.get("atomic_drift"))
    off_drift = _parse_int_list_8(off.get("atomic_drift"))
    return {
        "schema_valid": len(schema_errors) == 0,
        "schema_errors": schema_errors,
        "natural_prevalence_at_200k": nat_prev,
        "seeded_by_de_novo_excision": seeded_flag,
        "persistence_ticks_on": pt_on,
        "persistence_ticks_off": pt_off,
        "omega_epi_on": w_on,
        "omega_epi_off": w_off,
        "omega_ratio_on_over_off": ratio(w_on, w_off),
        "lineages_on": int(len(on_subs)),
        "lineages_off": int(len(off_subs)),
        "bootstrap_p_value": p_val,
        "total_transductions_on": int(on.get("total_transductions", 0))
        if _is_nonneg_int(on.get("total_transductions"))
        else 0,
        "total_clearances_on": int(on.get("total_clearances", 0))
        if _is_nonneg_int(on.get("total_clearances"))
        else 0,
        "atomic_drift_zero": on_drift is not None
        and off_drift is not None
        and all(x == 0 for x in (on_drift + off_drift)),
    }


def evaluate_gate2c(viral_stats, gate2c_cfg):
    if not viral_stats["schema_valid"]:
        return None
    return (
        bool(viral_stats["atomic_drift_zero"])
        and viral_stats["persistence_ticks_on"] >= gate2c_cfg["persistence_ticks_min"]
        and viral_stats["omega_epi_on"] > viral_stats["omega_epi_off"]
        and viral_stats["bootstrap_p_value"] is not None
        and viral_stats["bootstrap_p_value"] < gate2c_cfg["omega_p_lt"]
    )


def run_gate2c_self_tests(gate2c_cfg, expected_start_tick=200000):
    import copy

    def make_valid_fork(immune_enabled, weighted_omega, subs):
        return {
            "immune_enabled": immune_enabled,
            "start_tick": 200000,
            "end_tick": 260000,
            "persistence_ticks": 60000,
            "extinction_transitions": 0,
            "reappearances": 0,
            "viral_persistence_episodes": [[1, 60000, 60000]],
            "final_population": 100,
            "final_infected_hosts": 10,
            "final_live_infected_hosts": 10,
            "final_dormant_infected_spores": 2,
            "final_viral_mass_umol": 25,
            "final_extant_viral_strains": 6,
            "lineage_substitutions": subs,
            "omega_summary": {
                "extant_count": 6,
                "total_key_subs": sum(r[0] for r in subs),
                "total_neutral_subs": sum(r[1] for r in subs),
                "weighted_omega": weighted_omega,
            },
            "total_transductions": 3,
            "total_clearances": 4,
            "atomic_drift": ["0"] * 8,
            "series": [
                {
                    "step": 2000,
                    "tick": 202000,
                    "population": 100,
                    "infected_hosts": 10,
                    "dormant_infected_spores": 2,
                    "viral_mass_umol": 25,
                    "extant_viral_strains": 6,
                },
                {
                    "step": 60000,
                    "tick": 260000,
                    "population": 100,
                    "infected_hosts": 10,
                    "dormant_infected_spores": 2,
                    "viral_mass_umol": 25,
                    "extant_viral_strains": 6,
                },
            ],
        }

    valid = {
        "ticks": 60000,
        "natural_prevalence_at_200k": 0.04,
        "initial_live_population": 100,
        "initial_live_infected_hosts": 4,
        "initial_dormant_infected_spores": 1,
        "seeded_by_de_novo_excision": True,
        "seeded_strain_ids": [1, 2, 3],
        "immune_on": make_valid_fork(True, 5.0, [[5, 1]] * 6),
        "immune_off": make_valid_fork(False, 0.2, [[1, 5]] * 6),
    }
    st_ok = viral_bootstrap_omega(valid, gate2c_cfg, expected_start_tick)
    assert st_ok["schema_valid"] is True, st_ok
    assert evaluate_gate2c(st_ok, gate2c_cfg) is True

    # Historical checked-in report must return unverified (`None`).
    hist_path = ROOT / "artifacts/viral_2c.json"
    if hist_path.exists():
        hist_st = viral_bootstrap_omega(read(hist_path), gate2c_cfg, expected_start_tick)
        assert hist_st["schema_valid"] is False, hist_st
        assert evaluate_gate2c(hist_st, gate2c_cfg) is None

    # Regression 1: 30,000-tick pair & mismatched fork interval (`end_tick - start_tick != ticks`).
    short_pair = copy.deepcopy(valid)
    short_pair["ticks"] = 30000
    for fk in ("immune_on", "immune_off"):
        short_pair[fk]["end_tick"] = 230000
        short_pair[fk]["persistence_ticks"] = 30000
        short_pair[fk]["viral_persistence_episodes"] = [[1, 30000, 30000]]
        short_pair[fk]["series"] = [
            {
                "step": 30000,
                "tick": 230000,
                "population": 100,
                "infected_hosts": 10,
                "dormant_infected_spores": 2,
                "viral_mass_umol": 25,
                "extant_viral_strains": 6,
            }
        ]
    st_short = viral_bootstrap_omega(short_pair, gate2c_cfg, expected_start_tick)
    assert st_short["schema_valid"] is False and evaluate_gate2c(st_short, gate2c_cfg) is None

    bad_span = copy.deepcopy(valid)
    bad_span["immune_on"]["end_tick"] = 230000
    st_span = viral_bootstrap_omega(bad_span, gate2c_cfg, expected_start_tick)
    assert st_span["schema_valid"] is False and evaluate_gate2c(st_span, gate2c_cfg) is None

    # Regression 2: fork origin mismatches (`immune_on` 200k..260k vs `immune_off` 140k..200k, and both 140k..200k).
    bad_split_orig = copy.deepcopy(valid)
    bad_split_orig["immune_off"]["start_tick"] = 140000
    bad_split_orig["immune_off"]["end_tick"] = 200000
    bad_split_orig["immune_off"]["series"][0]["tick"] = 142000
    bad_split_orig["immune_off"]["series"][1]["tick"] = 200000
    st_so = viral_bootstrap_omega(bad_split_orig, gate2c_cfg, expected_start_tick)
    assert st_so["schema_valid"] is False and evaluate_gate2c(st_so, gate2c_cfg) is None

    bad_early_orig = copy.deepcopy(bad_split_orig)
    bad_early_orig["immune_on"]["start_tick"] = 140000
    bad_early_orig["immune_on"]["end_tick"] = 200000
    bad_early_orig["immune_on"]["series"][0]["tick"] = 142000
    bad_early_orig["immune_on"]["series"][1]["tick"] = 200000
    st_eo = viral_bootstrap_omega(bad_early_orig, gate2c_cfg, expected_start_tick)
    assert st_eo["schema_valid"] is False and evaluate_gate2c(st_eo, gate2c_cfg) is None

    # Regression 3: episode/terminal/series persistence contradictions:
    # (a) episode ends at 30,000 while terminal step 60,000 claims infected_hosts=10.
    bad_ep_term = copy.deepcopy(valid)
    bad_ep_term["immune_on"]["persistence_ticks"] = 30000
    bad_ep_term["immune_on"]["extinction_transitions"] = 1
    bad_ep_term["immune_on"]["viral_persistence_episodes"] = [[1, 30000, 30000]]
    st_et = viral_bootstrap_omega(bad_ep_term, gate2c_cfg, expected_start_tick)
    assert st_et["schema_valid"] is False and evaluate_gate2c(st_et, gate2c_cfg) is None

    # (b) terminal sample reports population=0 while final_population=100.
    bad_term_pop = copy.deepcopy(valid)
    bad_term_pop["immune_on"]["series"][1]["population"] = 0
    bad_term_pop["immune_on"]["series"][1]["infected_hosts"] = 0
    st_tp = viral_bootstrap_omega(bad_term_pop, gate2c_cfg, expected_start_tick)
    assert st_tp["schema_valid"] is False and evaluate_gate2c(st_tp, gate2c_cfg) is None

    # Regression 4: missing `omega_summary`/`weighted_omega`, AND zero epitope substitutions claiming nonzero `weighted_omega`.
    for key_del in ("omega_summary", "weighted_omega"):
        bad_omega = copy.deepcopy(valid)
        if key_del == "omega_summary":
            bad_omega["immune_off"].pop("omega_summary")
        else:
            bad_omega["immune_off"]["omega_summary"].pop("weighted_omega")
        st_om = viral_bootstrap_omega(bad_omega, gate2c_cfg, expected_start_tick)
        assert st_om["schema_valid"] is False and evaluate_gate2c(st_om, gate2c_cfg) is None

    bad_zero_k = copy.deepcopy(valid)
    for fk, w_val in (("immune_on", 0.01), ("immune_off", 0.0)):
        bad_zero_k[fk]["lineage_substitutions"] = [[0, 5]] * 6
        bad_zero_k[fk]["omega_summary"]["total_key_subs"] = 0
        bad_zero_k[fk]["omega_summary"]["total_neutral_subs"] = 30
        bad_zero_k[fk]["omega_summary"]["weighted_omega"] = w_val
    st_zk = viral_bootstrap_omega(bad_zero_k, gate2c_cfg, expected_start_tick)
    assert st_zk["schema_valid"] is False and evaluate_gate2c(st_zk, gate2c_cfg) is None

    bad_om_range = copy.deepcopy(valid)
    bad_om_range["immune_on"]["omega_summary"]["weighted_omega"] = 99.0
    st_or = viral_bootstrap_omega(bad_om_range, gate2c_cfg, expected_start_tick)
    assert st_or["schema_valid"] is False and evaluate_gate2c(st_or, gate2c_cfg) is None

    # Regression 5: initial live counts contradict `natural_prevalence_at_200k` or seeding branch.
    bad_init_ratio = copy.deepcopy(valid)
    bad_init_ratio["initial_live_infected_hosts"] = 0
    bad_init_ratio["natural_prevalence_at_200k"] = 0.10
    bad_init_ratio["seeded_by_de_novo_excision"] = False
    bad_init_ratio["seeded_strain_ids"] = []
    st_ir = viral_bootstrap_omega(bad_init_ratio, gate2c_cfg, expected_start_tick)
    assert st_ir["schema_valid"] is False and evaluate_gate2c(st_ir, gate2c_cfg) is None

    bad_skip_seed = copy.deepcopy(valid)
    bad_skip_seed["seeded_by_de_novo_excision"] = False
    bad_skip_seed["seeded_strain_ids"] = []
    assert viral_bootstrap_omega(bad_skip_seed, gate2c_cfg, expected_start_tick)["schema_valid"] is False

    bad_empty_seeds = copy.deepcopy(valid)
    bad_empty_seeds["seeded_strain_ids"] = []
    assert viral_bootstrap_omega(bad_empty_seeds, gate2c_cfg, expected_start_tick)["schema_valid"] is False

    bad_extra_seeds = copy.deepcopy(valid)
    bad_extra_seeds["initial_live_infected_hosts"] = 10
    bad_extra_seeds["natural_prevalence_at_200k"] = 0.10
    bad_extra_seeds["seeded_by_de_novo_excision"] = False
    assert viral_bootstrap_omega(bad_extra_seeds, gate2c_cfg, expected_start_tick)["schema_valid"] is False

    # Regression 6: tampered episodes, series end step, swapped immune flags, and nonzero drift.
    for mut in [
        lambda d: d["immune_on"].__setitem__("persistence_ticks", 59999),
        lambda d: d["immune_on"].__setitem__("immune_enabled", False),
        lambda d: d["immune_on"]["series"].__setitem__(1, {"step": 58000, "tick": 258000, "population": 100, "infected_hosts": 10, "dormant_infected_spores": 2, "viral_mass_umol": 25, "extant_viral_strains": 6}),
        lambda d: d["immune_off"].__setitem__("final_infected_hosts", 9),
    ]:
        bad = copy.deepcopy(valid)
        mut(bad)
        assert viral_bootstrap_omega(bad, gate2c_cfg, expected_start_tick)["schema_valid"] is False

    bad_drift = copy.deepcopy(valid)
    bad_drift["immune_on"]["atomic_drift"][0] = "1"
    st_dr = viral_bootstrap_omega(bad_drift, gate2c_cfg, expected_start_tick)
    assert st_dr["schema_valid"] is True and evaluate_gate2c(st_dr, gate2c_cfg) is False

    # Regression 7: invalid/float/None expected_start_tick must yield unverified, never skip origin binding.
    for bad_tick in (210000.0, None, True, 199999):
        st_bt = viral_bootstrap_omega(valid, gate2c_cfg, bad_tick)
        assert st_bt["schema_valid"] is False and evaluate_gate2c(st_bt, gate2c_cfg) is None

    # Regression 8: exact two-sided persistence counter reconciliation (upper & delayed tick-0 bounds).
    for ext_val, reapp_val in ((1, 0), (0, 1), (1, 1)):
        bad_cnt = copy.deepcopy(valid)
        bad_cnt["immune_on"]["extinction_transitions"] = ext_val
        bad_cnt["immune_on"]["reappearances"] = reapp_val
        st_cnt = viral_bootstrap_omega(bad_cnt, gate2c_cfg, expected_start_tick)
        assert st_cnt["schema_valid"] is False and evaluate_gate2c(st_cnt, gate2c_cfg) is None

    delayed_valid = copy.deepcopy(valid)
    delayed_valid["immune_on"]["viral_persistence_episodes"] = [[2, 60000, 59999]]
    delayed_valid["immune_on"]["persistence_ticks"] = 59999
    delayed_valid["immune_on"]["extinction_transitions"] = 1
    delayed_valid["immune_on"]["reappearances"] = 1
    st_dv = viral_bootstrap_omega(delayed_valid, gate2c_cfg, expected_start_tick)
    assert st_dv["schema_valid"] is True and evaluate_gate2c(st_dv, gate2c_cfg) is True

    delayed_bad = copy.deepcopy(delayed_valid)
    delayed_bad["immune_on"]["extinction_transitions"] = 0
    delayed_bad["immune_on"]["reappearances"] = 0
    st_db = viral_bootstrap_omega(delayed_bad, gate2c_cfg, expected_start_tick)
    assert st_db["schema_valid"] is False and evaluate_gate2c(st_db, gate2c_cfg) is None

    # Regression 9: sub-tolerance nonzero weighted_omega (5e-13) with zero key substitutions must be rejected.
    bad_tiny_om = copy.deepcopy(valid)
    bad_tiny_om["immune_on"]["lineage_substitutions"] = [[0, 1]] * 6
    bad_tiny_om["immune_on"]["omega_summary"]["total_key_subs"] = 0
    bad_tiny_om["immune_on"]["omega_summary"]["total_neutral_subs"] = 6
    bad_tiny_om["immune_on"]["omega_summary"]["weighted_omega"] = 5e-13
    bad_tiny_om["immune_off"]["lineage_substitutions"] = [[0, 5]] * 6
    bad_tiny_om["immune_off"]["omega_summary"]["total_key_subs"] = 0
    bad_tiny_om["immune_off"]["omega_summary"]["total_neutral_subs"] = 30
    bad_tiny_om["immune_off"]["omega_summary"]["weighted_omega"] = 0.0
    st_to = viral_bootstrap_omega(bad_tiny_om, gate2c_cfg, expected_start_tick)
    assert st_to["schema_valid"] is False and evaluate_gate2c(st_to, gate2c_cfg) is None

    # Regression 10: end-to-end `main()` handling of `evolution_proof.json["ticks"]`
    # across int, float, JSON null, missing key, and bool without crashing on Gate 2A or 2C.
    import contextlib
    import io
    import tempfile

    viral_210k = copy.deepcopy(valid)
    for fk in ("immune_on", "immune_off"):
        viral_210k[fk]["start_tick"] = 210000
        viral_210k[fk]["end_tick"] = 270000
        viral_210k[fk]["series"][0]["tick"] = 212000
        viral_210k[fk]["series"][1]["tick"] = 270000

    base_evo = {
        "ticks": 210000,
        "atomic_drift": ["0"] * 8,
        "control_atomic_drift": ["0"] * 8,
        "canonical": {
            "disparity": 3.0,
            "max_nodes": 3,
            "neural_variance": 0.1,
            "autotroph_count": 5,
            "heterotroph_count": 5,
            "isolated_clades": 3,
        },
        "control": {"disparity": 1.0, "mutations": 0},
        "initial": {"disparity": 1.0, "max_nodes": 1},
        "traits": [[0.0, 0.0]],
        "initial_planet": {"o2_ocean": 1, "methane_air": 1, "co2_ocean": 1, "np_ocean": 1},
        "final_planet": {"o2_ocean": 2, "methane_air": 2, "co2_ocean": 2, "np_ocean": 2},
        "motility_drift_ratio": 4.0,
        "taxis_gain_vs_shuffled": 0.1,
        "cataclysm": {
            arm: {
                "series": [
                    {
                        "tick": j * 2048,
                        "gross_fixed": j * 10,
                        "autotrophic_respired": j * 2,
                        "temperature_k": 288.0 + (0.1 if arm == "lip" and j == 9 else 0.0),
                        "dust_tau": 0.0,
                        "par": 1.0,
                        "ir_sediment": 1,
                        "deaths": 0,
                        "sulfate_tau": 0.0,
                        "co2_air": 1,
                        "o2_air": 1,
                        "omega_proxy": 1.0,
                        "biomass": 10,
                    }
                    for j in range(10)
                ]
            }
            for arm in ("control", "impact", "lip")
        },
    }

    with tempfile.TemporaryDirectory() as td:
        tmp_root = Path(td)
        out_dir = tmp_root / "out"
        rep_dir = tmp_root / "report"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "tests.log").write_text("", encoding="utf-8")
        save(
            out_dir / "mechanisms.json",
            {
                "atomic_drift": ["0"] * 8,
                "threads": [1, 4, 16],
                "state_5000": ["a"] * 3,
                "async_plate_commit": ["b"] * 3,
                "coarse_10_years": ["c"] * 2,
                "observer_5000": "a",
            },
        )
        save(
            out_dir / "mutations.json",
            {"executed": 0, "kill_fraction": 0.0, "infrastructure_errors": 0, "domains": {}},
        )
        save(
            out_dir / "deep_time.json",
            {
                "model_years": 20000,
                "geologic_years": 1000,
                "orbital_years": 50000,
                "crossing_pairs": [],
                "young_oceanic_area_fraction": 0.99,
                "atomic_drift": ["0"] * 8,
                "wall_seconds": 1.0,
                "samples": [
                    {
                        "orbital_year": i * 500,
                        "ice_umol": 100.0 + 10.0 * math.sin(i * 0.7) + (i % 3),
                    }
                    for i in range(100)
                ],
                "final_elevations_m": [-3000.0 + i * 10.0 for i in range(10)]
                + [1000.0 + i * 10.0 for i in range(10)],
                "mouth_area_length_m": [[10.0, 4.0], [100.0, 12.0], [1000.0, 40.0]],
            },
        )
        save(
            out_dir / "spatial_diagnostics.json",
            {
                "age_ridge_threshold_met": False,
                "peak_convergence_threshold_met": False,
                "rift_vent_threshold_met": False,
            },
        )
        save(out_dir / "static_audit.json", {"ok": True, "finding_count": 0})
        save(out_dir / "ablations.json", {"all_passed": False, "subsystems": []})
        save(out_dir / "performance.json", {"passed": False})
        save(out_dir / "land_fixture.json", {"exported": False})
        save(
            out_dir / "paired_replicates.json",
            [{"lip": {"biomass": 10}, "control": {"biomass": 20}}, {"lip": {"biomass": 12}, "control": {"biomass": 25}}],
        )
        save(out_dir / "recovery.json", {"measurement_checks": {}})
        save(out_dir / "soak.json", {"measurement_checks": {}})
        save(out_dir / "qa_checkpoints/index.json", [])
        save(out_dir / "viral_2c.json", viral_210k)

        for has_key, tick_val, exp_2a, exp_2c, exp_schema in [
            (True, 210000, "pass", "pass", True),
            (True, 210000.0, "fail", "unverified", False),
            (True, None, "fail", "unverified", False),
            (False, None, "fail", "unverified", False),
            (True, True, "fail", "unverified", False),
        ]:
            evo_case = copy.deepcopy(base_evo)
            if has_key:
                evo_case["ticks"] = tick_val
            else:
                evo_case.pop("ticks", None)
            save(out_dir / "evolution_proof.json", evo_case)
            with contextlib.redirect_stdout(io.StringIO()):
                rc = main(["--out", str(out_dir), "--report", str(rep_dir)])
            assert rc == 1
            sub = read(rep_dir / "subsystems.json")
            sci = read(out_dir / "science_metrics.json")
            row_2a = next(
                r for r in sub["checks"] if r["requirement"] == "Paired 200,000-tick bootstrap from 1-node basal life"
            )
            row_2c = next(r for r in sub["checks"] if r["requirement"].startswith("Gate 2C "))
            assert row_2a["status"] == exp_2a, (has_key, tick_val, row_2a)
            assert row_2c["status"] == exp_2c, (has_key, tick_val, row_2c)
            assert sci["viral_2c"]["schema_valid"] is exp_schema, (has_key, tick_val, sci["viral_2c"])

    print(json.dumps({"gate2c_self_test": "ok"}))


def run_missing_evidence_self_test():
    """Without evidence every gate check is unverified, nothing passes and nothing crashes."""
    import contextlib
    import io
    import tempfile
    from unittest import mock

    with tempfile.TemporaryDirectory() as td:
        out_dir, rep_dir = Path(td) / "empty folder", Path(td) / "report"
        out_dir.mkdir()

        def matrix():
            with contextlib.redirect_stdout(io.StringIO()):
                assert main(["--out", str(out_dir), "--report", str(rep_dir)]) == 1
            return read(rep_dir / "subsystems.json")

        sub = matrix()
        assert sub["phase_a_certified"] is False and sub["certified"] is False
        assert {r["gate"] for r in sub["checks"]} == {1, 2, 3, 4, 5}
        for r in sub["checks"]:
            if r["gate"] < 5:
                assert r["status"] == "unverified" and r["note"].startswith(("missing: ", "no automated check")), r
        assert not (out_dir / "evolution_proof.json").exists()

        # A file that lacks its values is not evidence either; a failed measurement stays a failure.
        save(out_dir / "mechanisms.json", {})
        save(out_dir / "static_audit.json", {"ok": False, "finding_count": 3})
        (out_dir / "recovery.json").write_text('{"measurement_checks": {"sig', encoding="utf-8")
        (out_dir / "evolution_proof.json").write_text('{"ticks": 2000', encoding="utf-8")
        launcher = {"checks": {"a": True}, "commit": "HEAD"}
        save(out_dir / "packaging.json", {"launcher": launcher, "container": {"checks": {}, "reason": "no daemon"}})
        # The rules of the launcher row are tried on a tree without edits of its files.
        with mock.patch.object(sys.modules[__name__], "changed_since", lambda *_: False):
            rows = {r["requirement"]: r for r in matrix()["checks"]}
        assert (out_dir / "evolution_proof.json").read_text(encoding="utf-8") == '{"ticks": 2000'
        cut = [r for r in rows.values() if r["evidence"] == "recovery.json"]
        assert cut and all(r["status"] == "unverified" and r["note"].startswith("unreadable: recovery.json") for r in cut), cut
        observer = rows["Observer labels independent at tick 5000"]
        assert observer["status"] == "unverified" and observer["note"].startswith("incomplete evidence: KeyError"), observer
        assert next(r for n, r in rows.items() if n.startswith("Static ban audit"))["status"] == "fail"
        assert rows["One-command native launcher, run end to end"]["status"] == "pass"
        assert rows["Container image and docker-compose.yml, built and run"]["note"] == "no daemon"
        assert read(rep_dir / "subsystems.json")["gates"]["5"] == "partial"

        # Evidence for another state of the packaging files, or for an unknown one, proves nothing.
        launcher_row = "One-command native launcher, run end to end"
        with mock.patch.object(sys.modules[__name__], "changed_since", lambda *_: True):
            row = next(r for r in matrix()["checks"] if r["requirement"] == launcher_row)
        assert row["status"] == "unverified" and "changed since" in row["note"], row
        for commit, says in ((None, "does not name"), ("0" * 40, "is not in this repository")):
            save(out_dir / "packaging.json", {"launcher": {**launcher, "commit": commit}})
            row = next(r for r in matrix()["checks"] if r["requirement"] == launcher_row)
            assert row["status"] == "unverified" and says in row["note"], row

        # The shader row needs the validator that reads the unchanged text.
        shader_row = "Every shader program of the browser client"
        log = [f"test {n} ... ok" for n in SHADER_TESTS]
        for last, status in (("ignored, needs glslangValidator", "unverified"), ("FAILED", "fail"), ("ok", "pass")):
            (out_dir / "tests.log").write_text("\n".join([*log, f"test {GLSLANG_TEST} ... {last}"]), encoding="utf-8")
            row = next(r for r in matrix()["checks"] if r["requirement"].startswith(shader_row))
            assert row["status"] == status, (last, row)
    print(json.dumps({"missing_evidence_self_test": "ok"}))


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--report", type=Path, default=ROOT / "verification/report")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    gates_bytes = (ROOT / "verification/gates.toml").read_bytes()
    assert blake3(gates_bytes).hexdigest() == FROZEN, "gates.toml digest mismatch"
    g = tomllib.loads(gates_bytes.decode("utf-8"))
    if args.self_test:
        run_gate2c_self_tests(g["gate2"]["c"])
        run_missing_evidence_self_test()
        return 0
    args.report.mkdir(parents=True, exist_ok=True)
    p = args.out
    rows = []

    def check(gate, name, test, source):
        note = None
        try:
            ok = test()
            ok = None if ok is None else bool(ok)
        except MissingEvidence as e:
            ok, note = None, str(e)
        except INCOMPLETE as e:
            ok, note = None, f"incomplete evidence: {type(e).__name__}: {e}"
        rows.append(
            dict(
                gate=gate,
                requirement=name,
                status="unverified" if ok is None else ("pass" if ok else "fail"),
                evidence=source,
                **({"note": note} if note else {}),
            )
        )

    def unit(name):
        return any(
            line.strip().endswith("::" + name + " ... ok")
            or line.strip() == "test " + name + " ... ok"
            for line in tests
        )

    log = p / "tests.log"
    tests = log.read_text(encoding="utf-8", errors="ignore").splitlines() if log.exists() else Absent("missing: tests.log")
    m = evidence(p, "mechanisms.json")
    e = evidence(p, "evolution_proof.json")
    v = evidence(p, "mutations.json")
    d = derive(planetary, evidence(p, "deep_time.json"))
    sp = evidence(p, "spatial_diagnostics.json")
    static = evidence(p, "static_audit.json")
    abl = evidence(p, "ablations.json")
    perf = evidence(p, "performance.json")
    viral = evidence(p, "viral_2c.json")
    viral_stats = derive(lambda: viral_bootstrap_omega(viral, g["gate2"]["c"], e.get("ticks")))

    # ---------------- GATE 1: MECHANISMS ----------------
    check(
        1,
        "Eight integer invariants in canonical, control, viral and geological experiments",
        lambda: all(
            int(x) == 0
            for a in [m["atomic_drift"], e["atomic_drift"], e["control_atomic_drift"], d["atomic_drift"]]
            for x in a
        )
        and viral_stats["atomic_drift_zero"],
        "mechanisms.json, evolution_proof.json, viral_2c.json, deep_time.json",
    )
    check(
        1,
        "Deterministic 1/4/16-thread state and pending plate computation",
        lambda: m["threads"] == g["gate1"]["threads"]
        and all(len(set(m[k])) == 1 for k in ["state_5000", "async_plate_commit"])
        and unit("thread_count_determinism_and_saturated_fixture")
        and unit("thread_determinism_1_4_16"),
        "mechanisms.json, tests.log",
    )
    check(
        1,
        "L2 on/off coarse-state equality over ten model years",
        lambda: len(set(m["coarse_10_years"])) == 1 and unit("ten_year_weather_invariance"),
        "mechanisms.json, tests.log",
    )
    check(
        1,
        "Observer labels independent at tick 5000",
        lambda: m["observer_5000"] == m["state_5000"][0],
        "mechanisms.json",
    )
    check(1, "Clock ladder and rejection of invalid configurations", lambda: unit("clocks"), "tests.log")
    check(
        1,
        "Rust and TypeScript little-endian GNS2 and GNS3 golden vectors",
        lambda: unit("vectors")
        and unit("gns3_all_seven_channels_roundtrip")
        and any(
            "Verified GNS2 (2 vectors) + GNS3 (7 channels) byte-identically" in ln
            or "typescript wire vectors passed" in ln
            for ln in tests
        ),
        "tests.log",
    )
    check(
        1,
        "Static ban audit (zero hardcoded taxa, omniscience, std transcendentals, recursion)",
        lambda: bool(static.get("ok")) and static.get("finding_count", 1) == 0,
        "static_audit.json",
    )
    check(
        1,
        "Mutation trials across all 4 domains (ledger, flux, sea_level, affinity)",
        lambda: v["executed"] >= g["gate1"]["targeted_mutants_min"]
        and v["executed"] <= g["gate1"]["mutants_max"]
        and v["kill_fraction"] >= g["gate1"]["mutation_kill_fraction_min"]
        and v["infrastructure_errors"] == 0
        and v.get("all_original_domains_tested") is True
        and set(v.get("domains", {}).keys()) == {"ledger", "flux", "sea_level", "affinity"},
        "mutations.json",
    )
    for name, test_fn in [
        ("All eight developmental forms verified by descriptors", "all_eight_developmental_forms_verified_by_descriptors"),
        ("No-master-switch 300 reachable morphotypes and epistasis", "no_master_switch_300_morphotypes_and_epistasis"),
        ("All eight forms triangulate to welded closed manifolds", "all_eight_forms_triangulate_to_welded_closed_manifolds"),
        ("Bioelectric wound regeneration pays exact mass and ATP", "bioelectric_wound_regeneration_pays_exact_mass_and_atp"),
        ("Spent and stored ATP closure", "living_subaccounts_and_atp_close"),
        ("Purcell scallop Stokes vs inertial ablation", "purcell_scallop_theorem_stokes_vs_inertial"),
        ("Legged 3D XPBD ground traction", "legged_3d_xpbd_requires_ground_friction"),
        ("Hydrostatic constant-volume constraint", "hydrostatic_constant_volume_constraint"),
        ("Modal flora matches full XPBD deflection, frequency and momentum", "modal_flora_matches_full_xpbd_deflection_frequency_and_momentum"),
        ("Physical props grasp, carry, momentum and detachment", "grasp_carry_momentum_conservation_and_detachment_limit"),
        ("Buoyancy and water-loss formula", "immersion_buoyancy_and_evaporation"),
        ("Occluded compound eye and chromatophore 5-sigma shift", "occluded_compound_eye_and_chromatophore_5sigma_shift"),
        ("Acoustics 3D-to-2D handoff, ridge diffraction, binaural and magneto/electro", "acoustics_binaural_ridge_echo_fvm_closure_and_magneto_electro"),
        ("Predictive learning, plasticity controls and imagination rollout", "periodic_learning_with_ablations"),
        ("Efference-copy reafference cancellation", "efference_copy_in_unpredictable_replay"),
        ("Molecular lock-and-key binding, catalysis, memory, autoimmunity, HGT, latency", "lock_and_key_binding_and_relabel_invariance"),
        ("Rain shadow, Clausius-Clapeyron and thermal hysteresis", "baroclinic_forcing"),
        ("Priority-Flood outlet balance", "runoff_outlet_closure"),
        ("Exact integral hypsometry", "integer_sea_volume_residual"),
        ("Shallow-water tsunami speed and crater/event forcing", "tsunami_wave_speed_matches_shallow_water"),
        ("Intraplate distance preservation", "geometry_and_rotation"),
    ]:
        check(1, name, lambda: unit(test_fn), "tests.log")

    check(
        1,
        "Molecular immunity, transduction, latency and confocal microscopy unit suite",
        lambda: all(
            unit(t)
            for t in [
                "receptor_deletion_collapses_catalysis",
                "hijack_and_burst_exact_i128_conservation",
                "adaptive_memory_halves_repeat_clearance_and_autoimmunity_triggers",
                "horizontal_gene_transfer_transduction_and_ablation",
                "latent_element_silent_until_stress",
                "confocal_microscopy_packet_roundtrip_and_probe_selectivity",
            ]
        ),
        "tests.log",
    )
    check(
        1,
        "Twenty-thousand-tick terrestrial fixture, above-water rain and runoff",
        lambda: bool(evidence(p, "land_fixture.json")["exported"]),
        "land_fixture.json",
    )
    check(1, "Age-ridge Spearman correlation >= 0.80", lambda: bool(sp["age_ridge_threshold_met"]), "spatial_diagnostics.json")
    check(1, "Highest elevations near convergent margins >= 0.70", lambda: bool(sp["peak_convergence_threshold_met"]), "spatial_diagnostics.json")
    check(1, "Hydrothermal vent localization >= 0.80", lambda: bool(sp["rift_vent_threshold_met"]), "spatial_diagnostics.json")
    check(
        1,
        "Automated >5-sigma subsystem ablation-sensitivity matrix (between-pair SD > 5)",
        lambda: bool(abl.get("all_passed"))
        and len(abl.get("subsystems", [])) >= 10
        and all(
            row.get("cohen_d", 0.0) > g["gate1"]["ablation_sigma_gt"]
            and row.get("sigma", 0.0) > g["gate1"]["ablation_sigma_gt"]
            for row in abl["subsystems"]
        ),
        "ablations.json",
    )
    check(
        1,
        "Saturated 9-phase CPU budget (4,096 free + 16,384 sessile, <= 1.5x overrun, >= 400 TPS)",
        lambda: bool(perf.get("passed"))
        and perf.get("saturation_fixture") is True
        and perf.get("free_organisms") == g["gate1"]["cpu"]["free"]
        and perf.get("sessile_flora") == g["gate1"]["cpu"]["sessile"]
        and perf.get("max_phase_overrun_factor", 99.0) <= g["gate1"]["cpu"]["overrun_factor_max"]
        and perf.get("measured_total_core_ms_per_tick", 99.0) <= sum(g["gate1"]["cpu"]["phase_core_ms"]),
        "performance.json",
    )

    # ---------------- GATE 2: SCIENTIFIC PROOFS ----------------
    a = derive(lambda: e["canonical"])
    control = derive(lambda: e["control"])
    initial = derive(lambda: e["initial"])
    r0 = derive(lambda: ratio(a["disparity"], initial["disparity"]))
    rc = derive(lambda: ratio(a["disparity"], control["disparity"]))
    hdb = derive(lambda: cluster_traits_hdbscan(e.get("body_geometry") or e["traits"]))

    check(
        2,
        "Paired 200,000-tick bootstrap from 1-node basal life",
        lambda: _is_nonneg_int(e.get("ticks"))
        and e["ticks"] >= g["gate2"]["a"]["ticks"]
        and initial["max_nodes"] == 1
        and control["mutations"] == 0,
        "evolution_proof.json",
    )
    budgets = ["o2_ocean", "methane_air", "co2_ocean", "np_ocean"]
    deltas = derive(lambda: {k: e["final_planet"][k] - e["initial_planet"][k] for k in budgets})
    check(
        2,
        "Oxygen, methane, carbon dioxide and nutrient inventories change",
        lambda: all(val != 0 for val in deltas.values()),
        "evolution_proof.json",
    )
    check(
        2,
        "Articulation (>= 3 nodes) and active neural variance",
        lambda: a["max_nodes"] >= g["gate2"]["a"]["nodes_min"] and a["neural_variance"] > 0,
        "evolution_proof.json",
    )
    check(
        2,
        "Autotrophs coexist with >50% ingested-carbon heterotrophs",
        lambda: min(a["autotroph_count"], a["heterotroph_count"]) > 0,
        "evolution_proof.json",
    )
    check(
        2,
        "Six-trait disparity >= 3x founders and >= 2x zero-mutation control",
        lambda: r0 is not None
        and rc is not None
        and r0 >= g["gate2"]["a"]["disparity_initial_min"]
        and rc >= g["gate2"]["a"]["disparity_control_min"],
        "evolution_proof.json",
    )
    check(
        2,
        "At least two distinct body-plan HDBSCAN clusters",
        lambda: hdb["cluster_count"] >= g["gate2"]["a"]["clusters_min"],
        "evolution_proof.json, science_metrics.json",
    )
    check(
        2,
        "Active motility > 3x drift and positive taxis vs shuffled sensors",
        lambda: e["motility_drift_ratio"] > g["gate2"]["a"]["motility_drift_ratio_gt"]
        and e["taxis_gain_vs_shuffled"] > g["gate2"]["a"]["taxis_gain_gt"],
        "evolution_proof.json",
    )
    check(
        2,
        "At least three reproductively isolated clades",
        lambda: a["isolated_clades"] >= g["gate2"]["a"]["clades_min"],
        "evolution_proof.json",
    )
    check(
        2,
        "20,000 model years and continental assembly/breakup cycle",
        lambda: d["years"] == g["gate2"]["b"]["model_years"] and d["assembly_breakup_crossings"] >= 1,
        "deep_time.json",
    )
    check(
        2,
        "Bimodal hypsometry dip p < 0.01 and >= 95% young oceanic crust < 200 Myr",
        lambda: d["dip_p"] < g["gate2"]["b"]["dip_p_lt"]
        and (d["young_oceanic_area_fraction"] or 0.0) >= g["gate2"]["b"]["young_crust_fraction_min"],
        "science_metrics.json",
    )
    hack_lo, hack_hi = g["gate2"]["b"]["hack_exponent"]
    check(2, "Hack exponent in [0.45, 0.70]", lambda: hack_lo <= d["hack_h"] <= hack_hi, "science_metrics.json")
    check(
        2,
        "Sustained orbital ice-volume spectral peak >= 5x background",
        lambda: any(
            x["interior_peak"]
            and (x["power_relative_to_local_median"] or 0.0) >= g["gate2"]["b"]["orbital_spectral_power_min"]
            for x in d["ice_spectrum"].values()
        ),
        "science_metrics.json",
    )
    gate2c_ok = derive(evaluate_gate2c, viral_stats, g["gate2"]["c"])
    check(
        2,
        "Gate 2C molecular viral persistence >= 30k ticks and omega_epi(on) > omega_epi(off) (p < 0.05)",
        lambda: gate2c_ok,
        "viral_2c.json, science_metrics.json",
    )
    causal = derive(impact_lip, e)
    ip = derive(lambda: causal["impact"])
    lip = derive(lambda: causal["lip"])
    check(
        2,
        "Impact NPP drops by >= 50% during first day",
        lambda: ip["npp_ratio_first_day"] is not None
        and ip["npp_ratio_first_day"] <= g["gate2"]["d"]["npp_drop_min"],
        "science_metrics.json",
    )
    check(
        2,
        "Recovery of positive NPP after dust clearing (tau < 0.5)",
        lambda: ip["dust_tau_last_day_start"] < g["gate2"]["d"]["recovery_optical_depth"]
        and (ip["npp_ratio_last_day"] or 0.0) > 0.0,
        "science_metrics.json",
    )
    check(
        2,
        "Impact PAR extinction matches exp(-tau/0.7) and finite global Ir deposition",
        lambda: ip["end_ir_umol"] > 0 and ip["max_absolute_par_error"] < g["gate1"]["geo"]["par_rel_error"],
        "science_metrics.json",
    )
    check(
        2,
        "LIP cooling, CO2 warming, O2 drop and calcite saturation drop",
        lambda: lip["minimum_delta_temperature_k"] < 0.0 < lip["final_delta_temperature_k"]
        and lip["final_delta_air_co2"] > 0
        and lip["final_delta_air_o2"] < 0
        and lip["final_delta_calcite_saturation"] < 0.0,
        "science_metrics.json",
    )
    reps = evidence(p, "paired_replicates.json")
    delta_bio = derive(lambda: [r["lip"]["biomass"] - r["control"]["biomass"] for r in reps])
    sigma = derive(lambda: ratio(abs(np.mean(list(delta_bio))), np.std(list(delta_bio), ddof=1)))
    check(
        2,
        "LIP paired biomass effect exceeds 5 between-pair SDs",
        lambda: sigma is not None and sigma > g["gate2"]["d"]["community_sigma_gt"],
        "paired_replicates.json",
    )

    # ---------------- GATE 3: PERSISTENCE & LIVE SERVER ----------------
    # Fail closed on the complete frozen check catalog (missing keys are FAIL, never skipped!).
    REQUIRED_RECOVERY_CHECKS = [
        "l5_pending_hard_kill_replay",
        "quarantine_isolation",
        "historical_http_forks_and_custom_worlds",
        "private_ancestor_competition",
    ]
    REQUIRED_SOAK_CHECKS = [
        "three_worlds_active",
        "live_ticks",
        "wall_duration",
        "rss_slope",
        "rss_band",
        "rss_total",
        "orbital_bandwidth",
        "macro_bandwidth",
        "subscribers",
        "supported_measurements_received",
        "microscopy_measurements_received",
        "gns3_all_seven_channels_live",
        "molecular_viral_fork_and_confocal_microscopy",
        "drill_core_phylogeny_and_phase_b_apis",
        "required_checkpoint_catalog",
        "disk_slowmo_replay",
        "globe_history",
        "process_survived",
    ]
    rec = evidence(p, "recovery.json")
    soak = evidence(p, "soak.json")
    rec_checks = derive(lambda: rec.get("measurement_checks", {}))
    soak_checks = derive(lambda: soak.get("measurement_checks", {}))
    for item in REQUIRED_RECOVERY_CHECKS:
        check(3, item.replace("_", " "), lambda: bool(rec_checks.get(item, False)), "recovery.json")
    for item in REQUIRED_SOAK_CHECKS:
        check(3, item.replace("_", " "), lambda: bool(soak_checks.get(item, False)), "soak.json")

    names = derive(lambda: [x["name"] for x in evidence(p, "qa_checkpoints/index.json")])
    check(
        3,
        "All seven requested checkpoint exports verified",
        lambda: set(names) == set(g["gate3"]["checkpoint_names"]),
        "qa_checkpoints/index.json",
    )
    check(
        3,
        "Tier-1 stored quantized globe and Tier-2 full-state history",
        lambda: unit("two_tier_atomic_history") and bool(soak["measurement_checks"].get("globe_history")),
        "soak.json, tests.log",
    )

    # ---------------- GATE 4: BROWSER RENDERING ----------------
    def no_check():
        raise MissingEvidence("no automated check of this exists yet")

    def shaders_checked():
        if not all(any(n in line for line in tests) for n in SHADER_TESTS):
            raise MissingEvidence("tests.log is from before the shader check")
        # `ignored` in the normal run; scripts/unit and verify.py run it when the tool is there.
        if not any(line.startswith(f"test {GLSLANG_TEST} ...") and "ignored" not in line for line in tests):
            raise MissingEvidence("glslangValidator did not run; naga alone misses implicit int-to-float conversions")
        return all(unit(n) for n in (*SHADER_TESTS, GLSLANG_TEST))

    check(
        4,
        "Every shader program of the browser client validated by naga and glslangValidator, broken ones refused",
        shaders_checked,
        "tests.log",
    )
    for name in [
        "WebGPU (WGSL) renderer in parity with WebGL2, SSIM >= 0.9 where an adapter exists",
        "No console, page or shader error in Chromium on the certified worlds",
        "Adult multicellular meshes have more than 500 welded vertices",
        "View 1: orbital planet",
        "View 2: reef and open water, flora sway cos >= 0.7 with the streamed current",
        "View 3: deep vents, luminance floor",
        "View 4: close-up of organisms",
        "View 5: creature inspector with vision, neural, genome and lineage panels",
        "View 6: time-lapse, drill core and Muller plot",
        "View 7: land with river and rain, rain pixels only where it rains",
        "View 8: snowball planet, albedo above the pre-glacial checkpoint",
        "View 9: eruption, lava pixels only where lava flows",
        "View 10: impact winter, sky luminance <= 0.6 of the twin",
        "View 11: confocal viral microscopy, Spearman >= 0.9 over 5 hosts",
        "View 12: spectrogram, predictive forebrain and causal card, colours within 5%",
    ]:
        check(4, name, no_check, "none")

    # ---------------- GATE 5: PACKAGING ----------------
    pack = evidence(p, "packaging.json")

    # Evidence counts for the state of these files that it was made with.
    packaging_files = {
        "launcher": ("scripts/launch.py", "scripts/heavy.py"),
        "container": ("Dockerfile", ".dockerignore", "docker-compose.yml"),
    }

    def packaged(part):
        checks = pack[part]["checks"]
        if not checks:
            raise MissingEvidence(pack[part].get("reason") or "not run")
        if "incomplete" in pack[part]:
            raise MissingEvidence(pack[part]["incomplete"])
        if changed_since(pack[part].get("commit"), packaging_files[part]):
            raise MissingEvidence(f"{' or '.join(packaging_files[part])} changed since commit {pack[part]['commit']} of the evidence")
        return all(v is True for v in checks.values())

    check(5, "One-command native launcher, run end to end", lambda: packaged("launcher"), "packaging.json")
    check(5, "Container image and docker-compose.yml, built and run", lambda: packaged("container"), "packaging.json")
    check(5, "ARCHITECTURE.md at the repository root", lambda: (ROOT / "ARCHITECTURE.md").is_file(), "ARCHITECTURE.md")
    check(
        5,
        "Every check of Gates 1-4 in this matrix is green",
        lambda: all(r["status"] == "pass" for r in rows if r["gate"] < 5),
        "subsystems.json",
    )

    def state(gate):
        passed = [r["status"] == "pass" for r in rows if r["gate"] == gate]
        if all(passed):
            return "pass"
        if gate <= 3:
            return "not_passed"
        return "partial" if any(passed) else "not_started"

    summary = {str(n): state(n) for n in range(1, 6)}
    phase_a = all(summary[str(n)] == "pass" for n in range(1, 4))
    certified = all(val == "pass" for val in summary.values())

    science_metrics = dict(
        deep_time=d,
        disparity_vs_initial=r0,
        disparity_vs_control=rc,
        hdbscan_clusters=hdb,
        motility_drift_ratio=derive(lambda: e["motility_drift_ratio"]),
        taxis_gain_vs_shuffled=derive(lambda: e["taxis_gain_vs_shuffled"]),
        isolated_clades=derive(lambda: a["isolated_clades"]),
        viral_2c=viral_stats,
        cataclysm=causal,
        biomass_twin_effect=derive(
            lambda: {
                "pairs": len(reps),
                "mean_difference": float(np.mean(list(delta_bio))),
                "sample_sd": float(np.std(list(delta_bio), ddof=1)),
                "abs_mean_over_sd": sigma,
            }
        ),
    )
    science_metrics = known(science_metrics)
    save(p / "science_metrics.json", science_metrics)
    if not isinstance(e, Absent):
        e["certified"] = phase_a
        e["measured_proofs"] = science_metrics
        e["environmental_stock_deltas_umol"] = known(deltas)
        save(p / "evolution_proof.json", e)
    qa_request = g["gate3"]["checkpoint_names"]
    exported = known(names) or []
    save(
        p / "qa_checkpoints/availability.json",
        {
            "requested": qa_request,
            "exported": exported,
            "missing": [k for k in qa_request if k not in exported],
            "endpoint_manifest": "index.json",
        },
    )
    save(
        args.report / "subsystems.json",
        dict(
            gates_blake3=FROZEN,
            gates=summary,
            phase_a_certified=phase_a,
            certified=certified,
            passed_checks=sum(1 for r in rows if r["status"] == "pass"),
            failed_checks=sum(1 for r in rows if r["status"] == "fail"),
            unverified_checks=sum(1 for r in rows if r["status"] == "unverified"),
            checks=rows,
        ),
    )
    not_passed = {s: [r["requirement"] for r in rows if r["status"] == s] for s in ("fail", "unverified")}
    print(json.dumps({"gates": summary, "phase_a_certified": phase_a, "certified": certified, **not_passed}, indent=2))
    # This runner certifies Gates 1-3; Gates 4 and 5 are listed but do not decide its result.
    return 0 if phase_a else 1


if __name__ == "__main__":
    raise SystemExit(main())
