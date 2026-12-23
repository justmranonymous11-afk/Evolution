# REJECT-BY-DEFAULT ROUND 2 SCIENTIFIC, THERMODYNAMIC & CONSERVATION REVIEW (`gpt-6.3-astra`, `xhigh`)

You previously reviewed Wave 2B2 + Seed-24 viral capacity sensitivity in `C:\Users\George\.gemini\antigravity\scratch\evolution\Evolution` and returned **REJECT** citing blocking defects in `scratch/wave2b2_review/astra63_post_impl.md`.
**DEFAULT POSTURE REMAINS REJECT.** Inspect the modified repository files, new regression tests, conservation audits, and fresh Seed-24 `16384/2048` evidence directly before deciding whether all Wave 2B2 commit blockers are resolved.

*(Note: Batch 2B-3 behavioral/ecological emergence improvements — neuromuscular expression, taxis/steering, swim speed, predation joint gating, modal/population caps — will execute on Seed-24 AFTER this Wave 2B2 correctness/conservation foundation commit and the R2B Performance Close pass; seeds `20261226..=20261230` remain strictly sealed.)*

---

## 1. Fixes Implemented for Every Scientific / Thermodynamic / Conservation Blocker

1. **Passive & Active Mechanical Energy Closure & Preloaded Resolution Scaling (`sim-life/src/mechanics.rs`, `sim-life/src/mechanics/proto3_simd.rs`):**
   - Extended `LaneWorkLedger` with `substep_work_pos_j` and `substep_work_net_j` and implemented `audit_substep_work_all` across all accepted substeps `0..N_SUB` (2-pointer ascending constraint-source merges across `gs`/`jac` edges, `H3`/`H5Pair` hinges, and `gs`/`jac` struts with unvisited resets + passive strut `prev_strut_u_j` / `prev_strut_f` capture), differential-tested live fast-prep vs unprepared CPG (`fast_prep_vs_unprepared_cpg_differential_parity`, `sim-life/src/mechanics.rs`), and bit-exact AVX2 quad, SSE2 `step_3d_pelagic_pair_cpg_bounds_audited` (+ `preloaded_zero_hold` nonzero `substep_work_pos_j` check), and legged oct parity (`p02_pelagic_audited_fast_prep_and_simd_bit_exact_scalar_parity`, `p02_legged_oct_audited_avx2_bit_exact_scalar_parity`).
   - Added closed passive-body multi-cycle convergence test `closed_passive_body_substep_energy_balance_and_nsub_convergence`: starting from converged `k_sweeps = 64` preload (`base_k64`), verifies exact discrete First-Law sum identity (`|r_sum| <= trial_tolerance_j()`, `max_abs_r_body_j <= 3.16e-21 J`), zero actuator work, physical energy decay (`cum_delta_e_mech < 0`, `cum_d_phys > 0`), Axis 1 GS sweep convergence `k = 2 -> 8 -> 32 -> 64` (`unchanged_target_gs_residual_j` dropping from `5.66e-13 J` to `7.58e-17 J`), and Axis 2 temporal refinement `n_sub = 4 -> 8 -> 16` at `k = 64` (Backward-Euler dissipation halving per substep doubling).
   - Added `land_analytical_state_invariant_to_3d_rendering_mechanics` (`sim-life/src/lib.rs:81774`, using unsealed seed `20261224`) confirming analytical land state invariance and zero double-benefit from rendering mechanics.

2. **Pre-Dispatch Expected-vs-Observed `work_unaudited_ticks` & R2B Gating (`sim-life/src/lib.rs`, `verification/src/bench_r2b.rs`, `scripts/bench_ac_r2b.py`):**
   - Instrumented pre-dispatch `scratch_p5_work_expected_flags` and `scratch_p5_work_write_counts`, reduced by `reduce_p5_work_ledgers()` (`sim-life/src/lib.rs:14714`) plus explicit land dispatch/write checks, catching missing, duplicate, and unexpected ledgers.
   - Tested negatively via `work_ledger_reduction_catches_missing_unaudited_duplicate_and_unexpected` (`sim-life/src/lib.rs:81713`).
   - `verification/src/bench_r2b.rs` and `scripts/bench_ac_r2b.py` (`summarize_r2b_json` enforcing unconditional `use_funded_target_slew`/`work_audit_active`, all 23 diagnostic fields & counter bounds, `OverflowError -> INVALID_JSON`, and decoupling frozen control checks from `work_closure_ok`, validated via 10 fault-injection cases) enforce `diag_hash_matches_timed`, `work_closure_ok`, and complete PDH `in_run_perf`/`in_run_def`/`in_run_util`/`checks` sidecar telemetry without discarding work-closure failure evidence when timing gates pass.

3. **Opt-F Optical Cache Equivalence (`sim-life/src/lib.rs:81514`):**
   - Extended `opt_f_optical_cache_equivalence_static_moving_modal_and_topo_change` to test static, moving, modal, topology-changing, `enable_f2 = false` AND `enable_f2 = true` (with `QuadTauBins`, `CanopyAttenTable`, `f2_dtau_out`), AND `bincode`-deserialized `Life` checkpoint cache rebuilds at bit-exact `to_bits()` equality.

4. **O(1) Viral Arena Integrity, Policy Validation & Diagnostic Policy Roundtrip (`sim-patho/src/{lib,strain}.rs`, `sim-world/src/lib.rs`, `world-server/src/history.rs`, `verification/src/main.rs`):**
   - Sealed `StrainArena::strains` (`strains_mut_invalidate()`), sealed `StrainArenaPolicy` override fields behind `validate_policy` / `try_set_diagnostic_cap_overrides`, added `clean_prune_policy` + `cached_linear_extinct_retained` tracking across `StrainArena`, `get_mut`, `PruneSession`, and `record_capacity_refusal` fast path, and added `strain::tests::policy_validation_and_64_64_to_64_63_linear_refusal_cache_parity` alongside CLI negative test `--diagnostic-strain-cap 63` (`rc=1`, `0` `.gnsz` files written) and `sim-world/src/lib.rs` warm/deserialized/`PruneSession` agreement tests.
   - Persisted `arena_policy` in GNSC v15 (`sim-patho/src/lib.rs`), updated world prune trigger `(self.patho.arena.effective_cap() * 7) / 8` (`sim-world/src/lib.rs:2384`), and tested via `gnsc_v15_diagnostic_viral_policy_roundtrip_and_v14_defaults` (`world-server/src/history.rs`).
   - Verified zero orphan infected hosts, zero duplicate host owners, and exact particle/organic/water/elemental closure across all viral + host + dormant-spore compartments via `World::audit()` + `WorldConservationAudit`.

5. **Full Seed-24 Conservation Audit (`verification/src/main.rs`):**
   - `pilot-taxis` computes `WorldConservationAudit` (`conservation_audit`) covering all 8 elemental deltas, `living_water_delta_umol`, `living_organic_delta_umol`, `particle_partition_delta_umol`, `orphan_infected_hosts`, `duplicate_host_owners`, and `World::audit()`, gating `zero_drift`.

---

## 2. Fresh Binary-Tied Verification Results

- **Fresh Release Build & Binary:** `cargo build --release --workspace` (`0` warnings, `BUILD_RC=0`), `target/release/verification.exe` SHA-256 = `0A25E0FD7E9AE6CBB74484183E93A83A30377FBACEC6760CE59023B73775A197`.
- **Workspace Tests (`cargo test --release --workspace -- --test-threads=1`):** **544 passed, 0 failed, 3 ignored** (`sim-life` 389, `sim-world` 55+1, `sim-patho` 27, `sim-geo` 22, `protocol` 7, `verification` 14+1, `world-server` 28+1).
- **CLI Negative Policy Check (`scratch/wave2b2_fix/bad_cap63.log`):** `--diagnostic-strain-cap 63` exits `1` with validation error and writes `0` `.gnsz` files.
- **Static Hygiene & Frozen Files:** `0` diff on all 6 frozen files vs `7c0d4f9`; `scripts/static_audit.py` -> `ok: true, finding_count: 0, self_test: 235/235`; `0` `.sqrt(` hits in sim crates; `0` sealed-seed hits across source paths.
- **`step0-check` (`scratch/wave2b2_fix/step0_check.json`):** `sat_zero_drift=true`, `sat_cand_zero_drift=true`, `ckpt_zero_drift=true`, 1T==8T hash parity, exact pinned v9 replay hashes (`26e108...`, `ckpt_woken_sexual_spores_preserved=124`).
- **Mode-Honest Benchmarks (`artifacts/performance.json` vs `scratch/wave2b2_fix/performance_r2b.json`):**
  - `saturation-bench` (`CLEAN_OK` Attempt 5): `404.51 TPS`, `10.0169 ms` XPBD (`overrun=1.25212`), `13.4383 ms` measured / `13.4844 ms` wall-derived total core ms, `passed = true`.
  - `saturation-bench-r2b` (Clean AC Attempt 3, `RC=5` on perf gate prior to post-commit R2B Perf Close): `302.82 TPS`, `12.4892 ms` XPBD, `16.8693 ms` measured / `16.9135 ms` wall-derived total core ms, `work_closure_ok = true`, `diag_hash_matches_timed = true`, `work_closure_violations = 0`, `work_unaudited_ticks = 0`, `work_nonfinite_ticks = 0`, `work_max_excess_j = 0.0`, `timed_audited_quad_hits = 23857`, `timed_audited_leg_oct_hits = 18360`, `workload_hashes_match = true`, `world_audit_passed = true` (plus 10-case fault-injection test suite `scratch/wave2b2_fix/test_r2b_wrapper.log` verifying `rc=5` evidence preservation on work-closure failure and `rc=1` `INVALID_JSON` rejection on tampered/inactive-audit/overflow payloads).
- **Fresh Full-Flag Seed-24 (`20261224`) `16384/2048` 40k Pilot + Saved Checkpoint Reload (`scratch/wave2b2_fix/arm_16384_2048/pilot_20261224_40000.{json,gnsz}`, `scratch/wave2b2_fix/inspect_ckpt.log`):**
  - `use_funded_target_slew = true`, `zero_drift = true`, `conservation_audit.world_audit_ok = true`, `elemental_zero_drift = true`, `elemental_deltas_umol = all "0"`, `living_water_delta_umol = 0`, `living_organic_delta_umol = 0`, `particle_partition_delta_umol = 0`, `orphan_infected_hosts = 0`, `duplicate_host_owners = 0`.
  - `work_closure_violations = 0`, `work_unaudited_ticks = 0`, `work_nonfinite_ticks = 0`, `work_max_excess_j = 0.0`, `work_audited_ticks = 4,545,012`, `work_funded_audited_ticks = 162,925`, `total_capacity_refusals = 0`.
  - `verification.exe inspect-world` on `pilot_20261224_40000.gnsz`: RC=0, `checkpoint_format_version = 15`, `checkpoint_provenance_notes = []`, `active_strains = 10278`, `peak_arena_occupancy = 14396`, `strain_cap = 16384`, `phase2_prune_threshold = 2048`, `zero_drift = true`.

---

## 3. Required Output Format

Begin with:
- **VERDICT:** `APPROVE_WAVE2B2_COMMIT` or `REJECT`
Provide:
- **Blocking Defects (if any)** for this Wave 2B2 correctness/conservation commit (separating non-blocking Batch 2B-3 Seed-24 emergence work & post-commit R2B perf close cleanly from commit-blocking correctness/conservation defects).
- **Verified Scientific / Conservation Evidence:** exact files, tests, and numbers directly verified.
- **Confirmed Next Priorities Post-Commit:** brief note on R2B Perf Close (`>= 400 TPS` / `XPBD <= 10.12 ms`) and Batch 2B-3 Seed-24 emergence experiments.
