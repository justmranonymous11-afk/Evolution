# REJECT-BY-DEFAULT POST-IMPLEMENTATION SCIENTIFIC & BIOLOGICAL REVIEW (`gpt-6.3-astra`, `xhigh`)

You are reviewing Wave 2B2 + Step 9 Seed-24 viral capacity sensitivity in `C:\Users\George\.gemini\antigravity\scratch\evolution\Evolution` prior to git commit and Batch 2B-3.
**DEFAULT POSTURE: REJECT.** Actively hunt for ANY evolutionary free-rider exploits, thermodynamic/ledger leaks, hardcoded biases, uncoupled sensor/fitness loops, artificial mortality/cap artifacts, or misleading metrics. Inspect source files directly — do not rely solely on summaries.

---

## 1. Wave 2B2 Scientific Mechanisms to Audit Directly in Repo

1. **Thermodynamic Work Closure & Funded Target Slew (`sim-life/src/mechanics.rs`, `proto3_simd.rs`, `legged_oct_avx2.rs`, `lib.rs`):**
   - Audit Opt E0–E2, `ActuatorEnergyState`, `escrow_only_ticks` / `fresh_paid_ticks` / `work_peel_only_ticks`, and SIMD vs scalar pelagic/legged work closure. Does EVERY positive mechanical stroke pay ATP honestly from live cellular/escrow energy with zero free mechanical work (`work_closure_violations == 0`, `work_max_excess_j == 0.0`, `work_unaudited_ticks == 0`)?
   - Check `Opt F` optical fast paths in `sim-life/src/lib.rs` (`projected_optical_area_units`, `canopy_bin_atten_from_taus_f2`, `compute_canopy_light_fields_with_proj_cache`): can any approximation alter Phase 2 eyes vs Phase 6 chloroplast coupling?
2. **GNSC v15 Actuator Continuity (`sim-life/src/organism_wire.rs`, `world-server/src/history.rs`):**
   - Verify no energy/stroke state resets or leaks across checkpoint save/load or lineage reconstruction.
3. **O(1) Viral Arena & PruneSession (`sim-patho/src/{lib,strain,host}.rs`):**
   - Audit capacity accounting, dormant spore vs live host vs extracellular field carrier tracking, refusal semantics (`mutation_capacity_refusals`, `excision_capacity_refusals`), and exact stoichiometric conservation across `sim-patho` and `sim-world`.
4. **Static Audit & Zero-Drift Invariants (`verification step0-check` & Seed-24 runs):**
   - All 8 conserved `i128` elemental invariants + `Pool::Living::Water` report `zero_drift: true` across baseline and all 3 Step 9 arms. `scripts/static_audit.py` reports 0 findings. Frozen files (`verification/gates.toml`, `sim-world/src/flux.rs`, etc.) unchanged from `7c0d4f9`.

---

## 2. Step 9 Empirical Data: 3-Arm Seed-24 (`20261224`, 40,000 ticks, R2B A5 flags) Viral Capacity Sensitivity

Seeds `20261226..=20261230` remain **strictly sealed**. Below are exact observed fields from `scratch/wave2b2_viral/summary_3arm_compact.json`:

| Metric | Baseline (`4096/default`) | Arm 1 (`4096 / 2048`) | Arm 2 (`16384 / 2048`) | Arm 3 (`16384 / 8192`) |
|---|---:|---:|---:|---:|
| Wall time (s) | — | 2042.25 | 2038.41 | 2059.97 |
| `zero_drift` | `true` | `true` | `true` | `true` |
| `work_closure_violations` / `unaudited` / `nonfinite` | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| `work_audited_ticks` | 4,582,859 | 4,506,369 | 4,545,012 | 4,545,012 |
| `work_debited_j_sum` / `work_pos_j_sum` | 0.30488 / 0.00260* | 0.30487 / 0.01072 | 0.33063 / 0.01165 | 0.33063 / 0.01165 |
| `peak_arena_occupancy` / `strain_cap` | 4096 / 4096 | 4096 / 4096 | 14396 / 16384 | 14440 / 16384 |
| `first_refusal_tick` | 33632 | 33632 | `null` | `null` |
| `total_capacity_refusals` (all mutation) | 13,127 | 13,408 (`23,371` umol) | 0 | 0 |
| `accepted_changed_daughters` | — | 30,722 | 40,485 | 40,485 |
| `active_strains` (`resident`) | 4094 | 4093 | 10,278 | 10,345 |
| `extant_strains` | 4094 | 4092 | 5,834 | 5,834 |
| `removable_extinct` / `linear_extinct_retained` / `mrca_extinct` | 0 / — / 0 | 0 / 0 / 1 | 4,444 / 0 / 0 | 4,440 / 71 / 0 |
| `carrier`: `dormant_spore_only` | — | 2,355 (`1654` single-carrier, `7446` umol) | 2,639 (`1851` single-carrier, `8555` umol) | 2,639 (`1851` single-carrier, `8555` umol) |
| `carrier`: `field_only` | 868 | 844 | 1,716 | 1,716 |
| `carrier`: `live_host_only` / `live_and_field` / `live_and_dormant` / `all_three` | 2513** / — / — / 713** | 130 / 222 / 39 / 282 | 281 / 479 / 61 / 353 | 281 / 479 / 61 / 353 |
| `live_hosts_infected` / `infected_dormant_spores` | 4778 / — | 4747 / 16761 | 4088 / 15765 | 4088 / 15765 |
| `auto` / `hetero` / `clades` | 7775 / 152 / 2 | 7728 / 185 / 2 | 7836 / 138 / 1 | 7836 / 138 / 1 |
| `d5b_outcomes`: `count` / `repro_after_stroke` / `viral_involved` | 47 / 16 / 36 | 47 / 16 / 36 | 43 / 19 / 33 | 43 / 19 / 33 |
| `pred_funnel`: `attempts` / `bites` / `near_biter_missing_gut_or_atp_ticks` | 0 / 0 / 28 | 0 / 0 / 28 | 0 / 0 / 28 | 0 / 0 / 28 |
| `top32`: `v_ratio` / `taxis_gain` / `dx_real` / `dx_shuf` | 0.0751 / -4.34e-6 / -4.34e-6 / 7.49e-10 | 0.0703 / -5.49e-6 / -5.65e-6 / -1.58e-7 | 0.0650 / -2.61e-6 / -2.61e-6 / 1.24e-9 | 0.0650 / -2.61e-6 / -2.61e-6 / 1.24e-9 |
| `reset_heritable_top32`: `v_ratio` / `taxis_gain` | 0.0738 / -5.82e-6 | 0.0697 / -7.39e-6 | 0.0629 / -5.94e-6 | 0.0629 / -5.94e-6 |
| `modal_conv_diag`: `created` / `lost` / `rej_active_cap` | 1815 / 215 / 185,658 | 1820 / 422 / 185,847 | 1759 / 389 / 179,512 | 1759 / 389 / 179,512 |
| `cap_telemetry`: `cap_denied_births` / `spore_cap_denied` | 5,888,494 / 799 | 5,887,657 / 710 | 5,905,952 / 780 | 5,905,952 / 780 |

(*Note: baseline predates Wave 2B2 work-pos capture fixes and `carrier_breakdown`; `2513**`/`713**` are baseline `occupancy_breakdown` `extant_host_only`/`extant_both`. Arm 1 vs Baseline also reflects small Seed-24 trajectory sensitivity after Wave 2B2 fixes, while Arm 2 == Arm 3 across all ecological/evolutionary counts!)

---

## 3. Specific Questions You MUST Answer Rigorously

1. **Commit Gate Verdict (`REJECT` or `APPROVE_WAVE2B2_COMMIT`):**
   - Are there ANY blocking scientific, thermodynamic, biological, or conservation defects in Wave 2B2 (`sim-life`, `sim-patho`, `sim-world`, `world-server`) that must be fixed BEFORE committing Wave 2B2?
2. **Viral Capacity & Dormant-Spore Carrier Analysis:**
   - Notice at `4096`, saturation occurs at tick `33,632` (`13,408` refusals), AND `2,355` of `4,092` extant strains (`57.5%`; `2,639/5,834` = `45.2%` at `16384`) exist purely inside dormant spores (`15,765–16,761` infected spores!) with `0` live hosts and `0` free virions. Meanwhile `16384/2048` and `16384/8192` took virtually the SAME wall time (~2038s vs 2042s) with zero refusals and identical biology.
   - Recommend the principled production viral cap / `PruneSession` / dormant-spore-virus biological model going forward (WITHOUT inventing arbitrary unphysical culling! Explain whether dormant spores naturally clear/senesce/decay or if `16384` + higher cap / biological spore viral dynamics is right, and check memory cost).
3. **Seed-24 Batch 2B-3 Scientific Diagnosis (BEFORE unsealing `20261226..=20261230`):**
   - Look honestly at the 40k Seed-24 numbers: `taxis_gain` is still negative/noise (`-2.6e-6`, `v_ratio ~ 0.065`), `pred_funnel` has `0` bites (`near_biter_missing_gut_or_atp_ticks = 28`), `hetero = 138..185`, `clades = 1..2`, `modal_conv_diag.rej_active_cap = 179,512`, `cap_denied_births = 5.9M`, while `causal_preloaded_32` shows real physical motion (`mean_net_d_prop_m = 2.8e-4`, `19` lineages reproduced after stroke).
   - Diagnose what is actually bottlenecking positive taxis (`taxis_gain > 0`), active heterotrophic predation (`bites > 0`), and `v_ratio > 3.0` on Seed-24 (`20261224`) under strict physics/zero-cheating rules, and prescribe Batch 2B-3 diagnostics/interventions to test ONLY on Seed-24 after Wave 2B2 + R2B perf close.
