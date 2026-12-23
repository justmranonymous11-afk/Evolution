# REJECT-BY-DEFAULT ROUND 3 SCIENTIFIC, THERMODYNAMIC & CONSERVATION REVIEW (`gpt-6.3-astra`, `xhigh`)

You previously reviewed Wave 2B2 + Seed-24 in `C:\Users\George\.gemini\antigravity\scratch\evolution\Evolution` (`scratch/wave2b2_review/astra63_r2.md`) and returned **`REJECT`** citing three concrete blocking defects (`B1`, `B2`, `B3`) plus a warm-up counter attribution defect in `verification/src/bench_r2b.rs`.
**DEFAULT POSTURE REMAINS REJECT.** Independently verify every fix directly on the current working tree, tests, and refreshed `target/release/verification.exe` before emitting a verdict.

*(Note: R2B Performance Close `302.61 -> >= 400 TPS` / `xpbd 12.61 -> <= 10.12 ms` and Batch 2B-3 Seed-24 biological emergence remain post-commit priorities; seeds `20261226..=20261230` remain strictly sealed.)*

---

## 1. Exact Remediations Implemented for Astra R2 Blockers `B1`, `B2`, `B3` & Warm-Up Attribution

1. **B1 — Structural Mechanical-Energy Accounting & Surviving Hinge Force Preservation (`sim-life/src/mechanics.rs`):**
   - Extended `pending_remapped_hinges` in `ActuatorEnergyWire` (`mechanics.rs:938`) and `ActuatorEnergyState` (`mechanics.rs:998`) from 6-tuple to 7-tuple `(u8, u8, u8, bool, f64, f64, [f64; 3])` carrying `prev_hinge_f`, with finite/non-negative validation in both `actuator_energy_wire()` (`mechanics.rs:13387-13397`) and `restore_actuator_energy_wire()` (`mechanics.rs:13549-13559`).
   - Added `ActuatorEnergyState::discard_legged_history_to_loss(&mut self) -> f64` (`mechanics.rs:1003-1025`) summing finite positive `prev_leg_anc_u_j` + `prev_leg_na_u_j` before clearing legged targets/energies/forces, and wired it into:
     - `remap_survivors()` (`mechanics.rs:9532-9633`), which now also accounts all `prev_edge_u_j`, unmatched `prev_hinge_u_j`, `prev_twist_u_j`, `prev_strut_u_j`, and cut-node `prev_hydro_u_j` into `last_structural_energy_loss_j`, while preserving `st.prev_hinge_f[idx]` in `pending_remapped_hinges`,
     - `reconcile_state_with_cache()` (`mechanics.rs:13116-13274`), restoring `next_hinge_f[idx] = pf` in the `Some(remapped)` path and accounting cleared `prev_hydro_u_j`/`prev_edge_u_j`/legged history in both branches,
     - both AVX2 oct (`mechanics.rs:30495`) and scalar (`mechanics.rs:31628`) legged history init/resize guards.
   - Added independent pre-edit vs post-edit regression test `mechanics::tests::structural_edit_energy_accounting_and_hinge_force_parity` (`mechanics.rs:49782-50049`):
     - **Probe A:** 6-node legged walker after 3 funded gait steps + distal severance (`sever_edge_with_map(5)` + `remap_survivors` + `reconcile_actuator_energy`), asserting `delta_structural_loss_j` exceeds `pre_edge_u` by discarded `pre_leg_u > 1e-9 J` and `(pre_total_u - post_total_u) - delta_loss_j` within `<= 1e-15 J`.
     - **Probe B:** Anguilliform swimmer alternating-phase stroke + tail severance, verifying intermediate `pending_remapped_hinges` GNSC wire roundtrip + NaN `prev_hinge_f` rejection, exact `(pre_total_u - post_total_u) - delta_loss_j` conservation (`<= 1e-15 J`), bit-exact `prev_hinge_target`/`prev_hinge_u_j`/`prev_hinge_f` preservation on every surviving hinge, and zero balance violations (`max_abs_r_body_j < 1e-15 J`) on subsequent funded and zero-budget steps.

2. **B2 — Partial-Budget Live Dispatch vs Causal/Unprepared Assay Equivalence (`sim-life/src/mechanics.rs`):**
   - Unified the `!pending_valid` branch of `step_3d_driven_cpg_bounds_transactional_opts()` (`mechanics.rs:14880-14906`) to invoke `self.prepare_cpg_targets_fast(...)` — the exact same target selection and transactional retry path used by live Phase 5 dispatch (`sim-life/src/lib.rs:32085`).
   - Aligned `trial.audit.param_work_{pos,net}_j` directly with realized `trial.audit.act_work_{pos,net}_j` on accepted trials (`mechanics.rs:15035-15036`, `15143-15144`, matching legged mechanics at `32375-32376`) and removed stale linearized `eval_candidate_param_work_cold` invocation from transactional retries (`mechanics.rs:15176-15183`).
   - Tightened `mechanics::tests::fast_prep_vs_unprepared_cpg_differential_parity` (`mechanics.rs:49627-49780`) across ALL five Astra R2 budgets (`zero`, `1e-7 J`, `1e-6 J`, `2e-6 J`, `1.0 J`) comparing `m_fast` (live dispatch), `m_unprep` (unprepared transactional), and `m_assay` (`step_3d_driven_cpg_with_work_audit_budget` causal assay entry point) with zero partial-budget skips: bit-exact `.to_bits()` parity required on `clamped`, `act_work_{pos,net}_j`, `substep_work_{pos,net}_j`, `param_work_{pos,net}_j`, COM `delta`, `pos`, `velocity`, and `actuator_energy_wire`.

3. **B3 & Warm-Up SIMD Counter Attribution (`verification/src/bench_r2b.rs`, `scripts/bench_ac_r2b.py`, `scratch/wave2b2_fix/test_r2b_wrapper.py`):**
   - In `verification/src/bench_r2b.rs:325-332`: zeroed the 6 diagnostic `stroke_audited_*` SIMD counters right after the 8-tick warm-up before cloning `w_1`/`w_8`/`w_diag`/`w_par`, so `timed_audited_*` and `audited_*` reflect only the 64-tick timed window (`21,137` pelagic quad hits and `16,320` legged oct hits).
   - Exported `work_funded_ticks`, `work_fresh_paid_ticks`, and `work_escrow_only_ticks` in `r2b_work_diagnostics` (`bench_r2b.rs:771-776`) and enforced exact zero-slack aggregate work reconciliation + funded-event identities in both `bench_r2b.rs:617-640` and `scripts/bench_ac_r2b.py` (`summarize_r2b_json` & `work_ok`), plus ACL-inheriting atomic output promotion in `bench_ac_r2b.py:514-519` so files are readable by both interactive users and `CodexSandboxUsers`.
   - Validated all 19 fault-injection/schema cases in `scratch/wave2b2_fix/test_r2b_wrapper.py`: genuine closure failures (`A`, `A2`, `N2`) remain preserved as `RC=5` `BENCH_GATE_FAILED`, while forged contradictions (`K`, `L`, `M`, `M2`, `N1`, `O`, `P` alongside `B`, `C`, `E`–`J`) fail with `RC=1` `INVALID_JSON` and never promote invalid payloads.

---

## 2. Fresh Binary-Tied Verification Evidence

- **Release Build & Binary (`scratch/wave2b2_fix/cargo_build_release.log`):** `0` compiler warnings; `target/release/verification.exe` SHA-256 = `26c6364da7f96a9984fbb8adb4f2bffe4eedf5f674e923b426cc3f562580325b`.
- **Workspace Test Suite (`scratch/wave2b2_fix/cargo_test_release.log`, `aad196fd...`):** **545 passed, 0 failed, 3 ignored, 0 warnings** (`--test-threads=1`), including `structural_edit_energy_accounting_and_hinge_force_parity`, tightened `fast_prep_vs_unprepared_cpg_differential_parity`, all `gnsc_v15_*` tests, and all SIMD parity tests.
- **Static & Hygiene Audits (`scratch/wave2b2_fix/disasm_unwind.log`, `bad_cap63.log`, `step0_check.json`):** `0` frozen diff vs `7c0d4f9` (including clean `artifacts/static_audit.json`), `scripts/static_audit.py --with-self-test` -> `finding_count: 0, 235/235`, `0` sealed-seed hits, `0` `.sqrt(` hits in sim crates, `FMA_WHOLE_EXE=0`, `AUDITED_OCT_MONOS=4`, `OVER_65536_FRAMES=0`, `--diagnostic-strain-cap 63` -> `RC=1` with `0` `.gnsz` files, `step0-check` pinned v9 hash `26e108ffa161...` + `124` sexual spores + zero drift.
- **Clean AC Frozen `saturation-bench` (`artifacts/performance.json` SHA `1770f1fe5f251301ddc56aecd2c294d2139c1b689217483d0bb3af447fb4d3a6`, telemetry `scratch/wave2b2_fix/perf_refresh_telemetry.json`):** Attempt 6 `CLEAN_OK` (`InRunDefMax=7.55%`, `BgCPU=1.94%`, `InRunPerf mean=142.83%`): `407.91 TPS`, `max_phase_overrun_factor=1.25287`, `wall_derived_total_core_ms=13.4003 ms`, `passed=true`.
- **Clean AC `saturation-bench-r2b` (`scratch/wave2b2_fix/performance_r2b.json` SHA `3cab6adca453ddb095d885e99b55853c4d68aed020a8cc14aa8c392127e1b111`, `.telemetry.json` `61929801...`):** Attempt 2 `BENCH_GATE_FAILED` `RC=5` (`InRunDefMax=7.51%`, `BgCPU=1.32%`, `InRunPerf mean=143.23%`): `302.61 TPS`, `xpbd_core_ms=12.6061 ms`, `work_closure_ok=true`, `diag_hash_matches_timed=true`, `0` violations/unaudited/nonfinite/zero_budget, `work_max_excess_j=0.0`, `work_pos_j_sum=2.107746 J <= work_debited_j_sum=40.133896 J`, `work_fresh_paid_ticks (41,934) + work_escrow_only_ticks (175) == work_funded_ticks (42,109) == work_funded_audited_ticks (42,109) + work_peel_only_ticks (0)`, `timed_audited_quad_hits == audited_quad_hits == 21,137`, `timed_audited_leg_oct_hits == audited_leg_oct_hits == 16,320`.
- **19-Case Wrapper Suite (`scratch/wave2b2_fix/test_r2b_wrapper.log` `be014b2d...`):** All 19 distinct test cases (`A`, `A2`, `B`–`J`, `K`, `L`, `M`, `M2`, `N1`, `N2`, `O`, `P`) passed (`RC=0`).
- **Full-Flag Seed-24 `16384/2048` 40k Pilot + `inspect-world` (`scratch/wave2b2_fix/arm_16384_2048/pilot_20261224_40000.{json,gnsz}`, `inspect_ckpt.log`):**
  - `pilot_20261224_40000.json` SHA `7a79421e...`, `.gnsz` SHA `0ee92e3f...`, `inspect_ckpt.log` SHA `67198d69...`: `use_funded_target_slew=true`, `zero_drift=true`, `world_audit_ok=true`, all 8 elemental deltas `"0"`, `living_water=0`, `living_organic=0`, `particle_partition=0`, `orphan=0`, `dup=0`, `4,545,012` audited ticks, `162,925` funded (`158,579` fresh + `4,346` escrow) = `162,925` funded audited + `0` peel-only, `work_max_excess_j=0.0`, `total_capacity_refusals=0`, `causal_preloaded_32` (`196,608` ON/OFF substeps, `0` violations), GNSC v15 clean (`checkpoint_provenance_notes = []`, `10,278` active / `5,834` extant / `14,396` peak strains at `16384/2048`).

---

## 3. Exact 17-File Commit Scope

15 modified tracked files (`Cargo.lock`, `artifacts/performance.json`, `sim-life/src/land.rs`, `sim-life/src/lib.rs`, `sim-life/src/mechanics.rs`, `sim-life/src/mechanics/legged_oct_avx2.rs`, `sim-life/src/mechanics/proto3_simd.rs`, `sim-life/src/organism_wire.rs`, `sim-patho/Cargo.toml`, `sim-patho/src/host.rs`, `sim-patho/src/lib.rs`, `sim-patho/src/strain.rs`, `sim-world/src/lib.rs`, `verification/src/main.rs`, `world-server/src/history.rs`) + 2 new files (`scripts/bench_ac_r2b.py`, `verification/src/bench_r2b.rs`). Zero edits to frozen files, `artifacts/static_audit.json`, or sealed seeds `20261226..=20261230`.

---

## 4. Required Output Format

Begin with:
- **VERDICT:** `APPROVE_WAVE2B2_COMMIT` or `REJECT`
State clearly whether `B1`, `B2`, `B3`, warm-up counter attribution, and commit scope pass independent verification with zero remaining commit-blocking defects, citing exact verified files/hashes/numbers.
