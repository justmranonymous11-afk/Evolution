# REJECT-BY-DEFAULT ROUND 4 SCIENTIFIC, THERMODYNAMIC & CONSERVATION REVIEW (`gpt-6.3-astra`, `xhigh`)

You previously reviewed Wave 2B2 + Seed-24 in `C:\Users\George\.gemini\antigravity\scratch\evolution\Evolution` (`scratch/wave2b2_review/astra63_r2.md` and `scratch/wave2b2_review/astra63_r3.md`). Following Round 3, all remaining R3 findings were fixed cleanly, rebuilt into a new release binary (`0` compiler warnings), and re-verified across the full test suite, static/disassembly audits, clean AC benchmarks, wrapper tests, and a full fresh 40k Seed-24 run.
**DEFAULT POSTURE REMAINS REJECT.** Independently verify every fix directly on the current working tree, tests, and refreshed `target/release/verification.exe` before emitting a verdict.

*(Note: R2B Performance Close `308.09 -> >= 400 TPS` / `xpbd 12.62 -> <= 10.12 ms` and Batch 2B-3 Seed-24 biological emergence remain post-commit priorities immediately following Wave 2B2 commit; seeds `20261226..=20261230` remain strictly sealed.)*

---

## 1. Complete Remediations for R2 + R3 Findings (`B1`, `B2`, `B3`, Warm-Up Attribution)

1. **B1 — Structural Mechanical-Energy Accounting, Consecutive-Cut Composition & Hinge Force Preservation (`sim-life/src/mechanics.rs`):**
   - Extended `pending_remapped_hinges` in `ActuatorEnergyWire` (`L938`) and `ActuatorEnergyState` (`L998`) to 7-tuples `(u8, u8, u8, bool, f64, f64, [f64; 3])` preserving `prev_hinge_f` with finite checks in `actuator_energy_wire()` (`L13387-13397`) and `restore_actuator_energy_wire()` (`L13549-13559`).
   - Added `ActuatorEnergyState::discard_legged_history_to_loss(&mut self) -> f64` (`L1003-1025`) wired across `remap_survivors()` (`L9532-9633`), `reconcile_state_with_cache()` (`L13116-13274`), and both legged AVX2 oct (`L30495`) and scalar (`L31628`) guards.
   - **R3 consecutive-cut fix:** Updated `remap_survivors()` (`L9532-9633`) to compose `st.pending_remapped_hinges.take()` across consecutive cuts before reconciliation so chained severance never loses or misattributes surviving hinge targets/energies/forces.
   - **Regression coverage (`structural_edit_energy_accounting_and_hinge_force_parity`, `L49782-50163`):** Probes A (legged walker cut), B (anguilliform swimmer cut + GNSC wire roundtrip + NaN `prev_hinge_f` rejection), and **Probe C** (`8 -> 7 -> 6` double cut + serialized pending wire roundtrip), all verified passing.

2. **B2 — Live Dispatch vs Causal/Unprepared Assay Parity & Shared Prepaid Escrow Helpers (`sim-life/src/mechanics.rs`, `sim-life/src/lib.rs`):**
   - Unified the `!pending_valid` branch of `step_3d_driven_cpg_bounds_transactional_opts()` (`mechanics.rs:14880-14906`) onto `self.prepare_cpg_targets_fast(...)`; aligned `trial.audit.param_work_{pos,net}_j` directly with realized `trial.audit.act_work_{pos,net}_j` (`L15035-15036`, `L15143-15144`) and removed `eval_candidate_param_work_cold` from transactional retries (`L15176-15183`, marked `#[allow(dead_code)]`).
   - Tightened `fast_prep_vs_unprepared_cpg_differential_parity` (`mechanics.rs:49627-49780`) across ALL five budgets (`0`, `1e-7 J`, `1e-6 J`, `2e-6 J`, `1.0 J`) requiring bit-exact `.to_bits()` parity across live fast-prep, unprepared path, and `step_3d_driven_cpg_with_work_audit_budget`.
   - **R3 live-vs-assay funding/debit unification (`sim-life/src/lib.rs`):** Factored shared `clamp_prepaid_escrow_uj` and `compute_prepaid_tick_debit_j` across all live Phase 5 and causal assay sites, and added `live_vs_causal_prepaid_debit_budget_bit_exact_parity` verifying 2,400+ transitions bit-for-bit.

3. **B3, Warm-Up Attribution, Zero-Slack Aggregate Closure & Windows ACL Fix (`verification/src/bench_r2b.rs`, `scripts/bench_ac_r2b.py`, `scratch/wave2b2_fix/test_r2b_wrapper.py`):**
   - Zeroed the 6 diagnostic `stroke_audited_*` SIMD counters right after the 8-tick warm-up (`bench_r2b.rs:325-332`) so `timed_audited_*` and `audited_*` measure only the 64-tick timed window (`21,137` pelagic quad hits, `16,320` legged oct hits).
   - Exported `work_funded_ticks`, `work_fresh_paid_ticks`, and `work_escrow_only_ticks` (`bench_r2b.rs:771-776`) and extracted pure `r2b_work_closure_ok` enforcing **exact zero-slack aggregate closure** (`work_pos_j_sum <= work_debited_j_sum` and `funded_audited > 0 || (debited == 0 && pos == 0)`), covered by Rust unit test `r2b_work_closure_rejects_any_aggregate_excess_or_unfunded_work`.
   - Enforced matching zero-slack aggregate closure at `max_excess_j == 0.0` in `scripts/bench_ac_r2b.py` while keeping `RC=5` `BENCH_GATE_FAILED` on genuine closure failures, plus ACL-inheriting sibling-temp output promotion (`tmp_promote` -> `os.replace`) so outputs remain readable by both `George` and `CodexSandboxUsers`.
   - Expanded `scratch/wave2b2_fix/test_r2b_wrapper.py` to **22 distinct cases** (adding `A2`, `K`–`S`), all passing (`WRAPPER_TEST_RC=0 DISTINCT_CASES=22`).

---

## 2. Fresh Binary-Tied Verification Evidence

- **Release Build & Binary (`scratch/wave2b2_fix/cargo_build_release.log` SHA `48bd8a3593cc4d423f460f32ad5e9a5d307519cc9a965d95148ca7eb808d4183`):** `0` compiler warnings (`BUILD_RC=0`); `target/release/verification.exe` SHA-256 = `8fa72a6be30c0d7c800ae07b6e339c3d961fb5b2ee5e799ab8da2e84aca45bf5`.
- **Workspace Test Suite (`scratch/wave2b2_fix/cargo_test_release.log` SHA `c936f3c6c0278a8222e1d22452dac9f71370e4546b9e73d6ab8a8ca8314fd9ca`):** **547 passed, 0 failed, 3 ignored, 0 warnings** (`--test-threads=1`).
- **Static & Hygiene Audits (`scratch/wave2b2_fix/disasm_unwind.log` SHA `d43a760d3c25deadcbac55b208be649472e3ff0cc6e35f8109bb14a5cf7d9808`, `scratch/wave2b2_fix/step0_check.json` SHA `80b5d588459f92ec5237444a4de59f25a64a59994efb1abf44277be6827e414d`):**
  - `0` diff across all 6 frozen files vs `7c0d4f9` and `0` diff on `artifacts/static_audit.json`;
  - `scripts/static_audit.py --with-self-test` -> `ok: true, finding_count: 0, 235/235`; `SEALED_HITS=0`, `SQRT_HITS=0`;
  - Disasm: `FMA_WHOLE_EXE=0`, `FMA_MECHANICS=0`, `AUDITED_OCT_MONOS=4`, `MAX_MECH_FRAME_BYTES=48680`, `OVER_65536_FRAMES=0`;
  - `--diagnostic-strain-cap 63` -> `CAP63_RC=1` (`0` `.gnsz`); `step0-check` -> `STEP0_RC=0`, `1T==8T` hashes, zero drift, pinned legacy v9 hash `26e108ffa16122b10144380804b1c7ea67df1b3745075aeab6ae28ab6786eac4`, `124` sexual spores.
- **Clean AC Frozen `saturation-bench` (`artifacts/performance.json` SHA `f40d3a8704a34c0d620e7a5e31ac75ba8d46584541d1be808078192c577e1a26`, telemetry `scratch/wave2b2_fix/perf_refresh_telemetry.json` SHA `88ab31961ba5c157f7aa0030dce03c569a7bb148684ede183e4f78acf2ec29e8`):**
  - Attempt 1/11 `CLEAN_OK` (`BgCPU=1.78%`, `InRunPerf mean=142.02%`, `InRunDef max=7.58%`): `measured_8thread_saturated_tps = 407.9754`, `max_phase_overrun_factor = 1.25905`, `wall_derived_total_core_ms = 13.4711 ms`, `passed = true`.
- **Clean AC `saturation-bench-r2b` (`scratch/wave2b2_fix/performance_r2b.json` SHA `d186c1c60b78ec645d3cb85326f7cd3aeecf246faafbddca8f1f5079999102a0`, telemetry `scratch/wave2b2_fix/performance_r2b.json.telemetry.json` SHA `02b4575cf18cffb8ab77747f6fb7ffeca7744b49236b5c35594e1cd1722c9eed`):**
  - Attempt 3/11 `BENCH_GATE_FAILED` `RC=5` (`BgCPU=1.86%`, `InRunPerf mean=143.28%`, `InRunDef max=0.00%`): `308.0908 TPS`, `xpbd_core_ms = 12.6175 ms`, `enable_f2_same_layer_par = true`, `work_closure_ok = true`, `diag_hash_matches_timed = true`, `work_audited_ticks = 215405`, `0` violations/unaudited/nonfinite/zero_budget, `work_max_excess_j = 0.0`, `work_pos_j_sum = 2.1077456847735783 <= work_debited_j_sum = 40.13389576579293`, `41934 + 175 == 42109 == 42109 + 0`, `timed_audited_quad_hits == audited_quad_hits == 21137`, `timed_audited_leg_oct_hits == audited_leg_oct_hits == 16320`.
- **22-Case Wrapper Suite (`scratch/wave2b2_fix/test_r2b_wrapper.log` SHA `2baf4244dc5ce2087021904c01dc749fc2c244f36e768b47ad6851b4cc0b0434`):** `WRAPPER_TEST_RC=0 DISTINCT_CASES=22`.
- **Fresh Full-Flag Seed-24 `16384/2048` 40k Pilot + `inspect-world` on `8fa72a6be...` (`scratch/wave2b2_fix/arm_16384_2048/`):**
  - `pilot_20261224_40000.json` SHA `7a79421e80919c72ae5ce5c597f373cd6451a6234bccfce21bb4b1762a776325`, `pilot_20261224_40000.gnsz` SHA `0ee92e3f4ed8334d54e221d814064c24bcea7ba8815ea7d82d4d0ce9c4afc614`, `inspect_ckpt.log` SHA `67198d698b3a857c107363bfd3e07c05d6a761ac0a99345ae8f43125c3b5c023`.
  - Recorded configuration: `seed = 20261224`, `ticks = 40000`, `enable_f2_same_layer_par = false` *(explicitly distinct from `saturation-bench-r2b`'s `enable_f2_same_layer_par = true`)*, `use_funded_target_slew = true`, `zero_drift = true`.
  - `conservation_audit`: `world_audit_ok = true`, `elemental_zero_drift = true`, all 8 elemental deltas (`C`, `Ca`, `Fe`, `H2`, `Ir`, `NP`, `O`, `S`) = `"0"`, `living_water_delta_umol = 0`, `living_organic_delta_umol = 0`, `particle_partition_delta_umol = 0`, `orphan_infected_hosts = 0`, `duplicate_host_owners = 0`.
  - `stroke_counters`: `work_audited_ticks = 4545012`, `cmd_ticks = 162925`, `fresh_paid_ticks (158579) + escrow_only_ticks (4346) == funded_ticks (162925) == work_funded_audited_ticks (162925) + work_peel_only_ticks (0)`, `work_closure_violations = 0`, `work_unaudited_ticks = 0`, `work_nonfinite_ticks = 0`, `work_zero_budget_ticks = 0`, `work_max_excess_j = 0.0`, `work_pos_j_sum = 0.011650798695024587 <= work_debited_j_sum = 0.3306325545408183`, `audited_quad_hits = 971281`, `audited_quad_budget_fallbacks = 0`, `audited_quad_other_fallbacks = 2498`, `fresh_paid_uj = 330655`.
  - `arena_capacity_audit`: `strain_cap = 16384`, `phase2_prune_threshold = 2048`, `active_strains = 10278`, `extant_strains = 5834`, `peak_arena_occupancy = 14396`, `total_capacity_refusals = 0`.
  - `inspect-world` & `causal_preloaded_32`: `zero_drift = true`, `checkpoint_provenance_notes = []`, `strain_cap = 16384`, `0` closure/balance/nonfinite violations.

---

## 3. Exact 17-File Commit Scope

- 15 modified tracked files: `Cargo.lock`, `artifacts/performance.json`, `sim-life/src/land.rs`, `sim-life/src/lib.rs`, `sim-life/src/mechanics.rs`, `sim-life/src/mechanics/legged_oct_avx2.rs`, `sim-life/src/mechanics/proto3_simd.rs`, `sim-life/src/organism_wire.rs`, `sim-patho/Cargo.toml`, `sim-patho/src/host.rs`, `sim-patho/src/lib.rs`, `sim-patho/src/strain.rs`, `sim-world/src/lib.rs`, `verification/src/main.rs`, `world-server/src/history.rs`.
- 2 new files: `scripts/bench_ac_r2b.py`, `verification/src/bench_r2b.rs`.
- Zero edits to frozen files, `artifacts/static_audit.json`, or sealed seeds `20261226..=20261230`.

---

## 4. Required Output Format

Begin with:
- **VERDICT:** `APPROVE_WAVE2B2_COMMIT` or `REJECT`
State clearly whether all R2/R3 findings (`B1`, `B2`, `B3`, warm-up attribution), refreshed binary-tied verification evidence, and the exact 17-file commit scope pass independent inspection with zero remaining commit-blocking defects, citing verified files, hashes, and numbers.
