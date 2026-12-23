import json
import os
import statistics

arms = [
    ("A2", r"C:\Users\George\.gemini\antigravity\brain\d983f592-949f-4cbd-a00c-10cf2344e7aa\scratch\step1_r2\A2\pilot_taxis.json"),
    ("A3", r"C:\Users\George\.gemini\antigravity\brain\d983f592-949f-4cbd-a00c-10cf2344e7aa\scratch\step1_r2\A3\pilot_taxis.json"),
    ("A4", r"C:\Users\George\.gemini\antigravity\brain\d983f592-949f-4cbd-a00c-10cf2344e7aa\scratch\step1_r2\A4\pilot_taxis.json"),
    ("A5_matched", r"scratch\step1_r2_A5_matched\pilot_20261224_40000.json"),
    ("A5_bonus", r"scratch\r2b_seed24_40k\pilot_20261150_40000.json"),
]

# Also check if A0 exists in brain scratch
a0_candidates = [
    r"C:\Users\George\.gemini\antigravity\brain\d983f592-949f-4cbd-a00c-10cf2344e7aa\scratch\step1_r2\A0\pilot_taxis.json",
    r"C:\Users\George\.gemini\antigravity\brain\d983f592-949f-4cbd-a00c-10cf2344e7aa\scratch\step1_r2\a1_rescore_a0.json",
]
for cand in a0_candidates:
    if os.path.exists(cand):
        print("FOUND A0/RESCORE:", cand)

loaded = []
for name, path in arms:
    d = json.load(open(path, "r", encoding="utf-8-sig"))
    loaded.append((name, d))

a4_cfg = loaded[2][1].get("config", {})
print("=== 1. CONFIG DIFFS VS A4 ===")
for name, d in loaded:
    cfg = d.get("config", {})
    diffs = {k: (a4_cfg.get(k), cfg.get(k)) for k in sorted(set(a4_cfg) | set(cfg)) if a4_cfg.get(k) != cfg.get(k)}
    print(f"  {name}: {diffs}")

print("\n=== 2. MATCHED SIDE-BY-SIDE SUMMARY ===")
for name, d in loaded:
    sym = d.get("symmetry_audit", {})
    s = d["seeds"][0]
    r2 = s.get("r2_audit", {})
    sc = r2.get("stroke_counters", {})
    pca = r2.get("physical_causal_assay", {})
    pca_r = pca.get("report", {})
    flat_r = r2.get("physical_causal_flat_null", {}).get("report", {})
    st1 = r2.get("strict_tier1_cohort", {})
    t32 = s.get("top32", {})
    rh = s.get("reset_heritable_top32", {})
    cues = s.get("cues", {})
    d5b = s.get("d5b_funnel", {})
    ms = r2.get("modal_sway_audit", {})
    ac = r2.get("arena_capacity_audit", {})
    pf = s.get("pred_funnel", {})
    bc = s.get("buoyancy_census", {})
    print(f"\n--- {name} (seed={s.get('seed')}, ticks={s.get('ticks')}) ---")
    print("  invariants:", {
        "zero_drift": s.get("zero_drift"),
        "basal_all_zero": sym.get("basal_all_zero"),
        "mirror_bias_max": sym.get("mirror_bias_max"),
        "substep_clamp": s.get("substep_clamp_activations"),
        "substep_guard": s.get("substep_guard_entries"),
        "substep_nonfinite": s.get("substep_nonfinite_recoveries"),
        "unmatched_deaths": d5b.get("unmatched_deaths"),
    })
    print("  top32:", {k: t32.get(k) for k in ["v_ratio", "taxis_gain", "dx_real", "dx_shuf", "max_single_v_ratio", "n_photo_dom", "n_hetero_dom", "n_tested"]})
    print("  reset_heritable_top32:", {k: rh.get(k) for k in ["v_ratio", "taxis_gain", "dx_real", "dx_shuf"]})
    print("  strict_tier1_cohort:", st1)
    print("  cues:", {k: {"vr": cues.get(k, {}).get("v_ratio"), "tg": cues.get(k, {}).get("taxis_gain")} for k in ["light_only", "chem_only", "dir_light_only", "dir_chem_only", "opposed"] if k in cues})
    print("  physical_causal_assay:", {
        "assay_n": pca.get("assay_n"),
        "strict_n": pca.get("strict_n"),
        "used_fallback": pca.get("used_fallback"),
        "mean_active_speed_ms": pca_r.get("mean_active_speed_ms"),
        "mean_d_prop_along_grad_m": pca_r.get("mean_d_prop_along_grad_m"),
        "mean_net_d_prop_m": pca_r.get("mean_net_d_prop_m"),
        "clone_loo": [pca_r.get("clone_loo_min_d_prop_x_m"), pca_r.get("clone_loo_max_d_prop_x_m")],
        "heading_loo": [pca_r.get("heading_loo_min_d_prop_x_m"), pca_r.get("heading_loo_max_d_prop_x_m")],
        "closure_violation_ticks": pca_r.get("closure_violation_ticks"),
        "zero_budget_work_ticks": pca_r.get("zero_budget_work_ticks"),
        "mean_debited_j": pca_r.get("mean_debited_j"),
        "mean_work_pos_j": pca_r.get("mean_work_pos_j"),
        "mean_substep_work_pos_j": pca_r.get("mean_substep_work_pos_j"),
        "flat_null_grad_m": flat_r.get("mean_d_prop_along_grad_m"),
        "flat_null_speed": flat_r.get("mean_active_speed_ms"),
    })
    print("  stroke_counters:", {k: sc.get(k) for k in [
        "cmd_ticks", "funded_ticks", "fresh_paid_ticks", "escrow_only_ticks",
        "fresh_paid_uj", "work_audited_ticks", "work_closure_violations",
        "work_debited_j_sum", "work_pos_j_sum", "work_unaudited_ticks", "work_zero_budget_ticks"
    ]})
    print("  d5b_funnel:", {k: d5b.get(k) for k in [
        "births_post_t0", "clonal_births_post_t0", "sexual_births_post_t0",
        "stage1_birth_motile_graph3_mus008", "stage2_matured_nodes3_unanchored",
        "stage3_neuromuscular_neural002", "stage4_paid_stroke_positive",
        "stage4_reproduced_after_stroke", "any_paid_stroke_count",
        "any_paid_stroke_never_stage3_count", "any_paid_stroke_non_stage4_count",
        "paid_stroke_events_total", "paid_stroke_uj_total",
        "eq_1uj_stroke_events", "le_2uj_stroke_events", "3_to_5uj_stroke_events", "gt5uj_stroke_events"
    ]})
    print("  modal_sway_audit:", ms)
    print("  arena_capacity_audit:", ac)
    print("  pred_funnel:", {k: pf.get(k) for k in ["attempts", "contacts", "bites", "penetrations", "deaths"]})
    print("  ecology:", {
        "auto": s.get("auto"),
        "hetero": s.get("hetero"),
        "clades": s.get("clades"),
        "neural_gt05_sub": s.get("neural_gt05_sub"),
        "buoyancy_census": bc,
    })

print("\n=== 3. INSPECT-WORLD (20261224) HIGHLIGHTS ===")
iw = json.load(open(r"scratch\step1_r2_A5_matched\inspect_20261224_40000.json", "r", encoding="utf-8-sig"))
for k in [
    "tick", "population", "clades", "loci_ge3", "motile_gt03", "motile_ge08",
    "neural_gt01", "nonzero_wref", "mean_active_speed_ms", "max_active_speed_ms",
    "mean_drive_w", "mean_turn_w", "mean_abs_drive_w", "mean_abs_turn_w",
    "buoyancy_depth_frac", "pred_funnel", "predation_deaths", "detritus_budget",
    "modal_sway", "anchor_adhesion_census", "arena_capacity_audit",
    "land_births", "live_land", "regeneration_events", "ocean_chem_wet",
    "taxis_assay", "zero_drift", "top_motile_sample"
]:
    if k in iw:
        val = iw[k]
        if k == "top_motile_sample":
            print(f"  top_motile_sample (first 6 of {len(val)}):", json.dumps(val[:6]))
        else:
            print(f"  {k}: {json.dumps(val)}")

print("\n=== 4. DIAG-SWIM SUMMARIES ===")
for label, path in [
    ("20261224 (A5_matched)", r"scratch\step1_r2_A5_matched\diag_swim_20261224.json"),
    ("20261150 (A5_bonus)", r"scratch\r2b_seed24_40k\diag_swim_20261150.json"),
]:
    ds = json.load(open(path, "r", encoding="utf-8-sig"))
    print(f"\n--- diag-swim {label} ---")
    print("  keys:", sorted(ds.keys()))
    for k in sorted(ds.keys()):
        if k in ("canonical_rows", "cohort_rows", "evolved_rows"):
            rows = ds[k]
            print(f"  {k}: len={len(rows)}")
            if isinstance(rows, list) and rows:
                # group by stroke_amp_requested
                by_amp = {}
                for r in rows:
                    amp = r.get("stroke_amp_requested", r.get("amp", "native"))
                    by_amp.setdefault(amp, []).append(r)
                for amp, rs in sorted(by_amp.items(), key=lambda kv: (-1 if kv[0] is None else float(kv[0]))):
                    vrs = [x.get("v_ratio", 0.0) for x in rs if x.get("v_ratio") is not None]
                    if vrs:
                        print(f"    amp={amp}: n={len(rs)} mean_vr={statistics.mean(vrs):.4f} med_vr={statistics.median(vrs):.4f} max_vr={max(vrs):.4f} ge3={sum(v >= 3.0 for v in vrs)}")
        else:
            v = ds[k]
            if isinstance(v, dict) and len(json.dumps(v)) > 2500:
                print(f"  {k}: subkeys={sorted(v.keys())}")
                for sk, sv in sorted(v.items()):
                    if isinstance(sv, dict):
                        compact = {kk: sv.get(kk) for kk in ["n", "median_v_ratio", "max_v_ratio", "median_funded_amp_mean", "median_atp_exact_8t_pct_of_maint", "median_disp_256t_m", "v_ratio"]}
                        print(f"    {sk}: {compact}")
                    else:
                        print(f"    {sk}: {sv}")
            else:
                print(f"  {k}: {json.dumps(v)}")
