# REJECT-BY-DEFAULT ROUND 5 SCIENTIFIC, THERMODYNAMIC & CONSERVATION REVIEW (`gpt-6.3-astra`, `xhigh`)

You previously reviewed Wave 2B2 + Seed-24 in `C:\Users\George\.gemini\antigravity\scratch\evolution\Evolution` (`scratch/wave2b2_review/astra63_r4.md`), where `B2`, Warm-up Attribution, Seed-24 conservation, and the 17-file commit scope passed while you identified two remaining commit-blocking defects (`B1` cache-dependent post-severance trajectory + contradictory wire acceptance, and `B3` escrow funding upper bound + SIMD lane coverage + Rust/Python bound alignment). Both defects plus your minor `B2` inline-arithmetic note have now been remediated, rebuilt into a new release binary (`0` compiler warnings), and freshly re-verified end-to-end.
**DEFAULT POSTURE REMAINS REJECT.** Independently verify every fix directly against the current working tree, tests, and refreshed `target/release/verification.exe` before emitting a verdict.

*(Note: R2B Performance Close `311.58 -> >= 400 TPS` / `xpbd 12.61 -> <= 10.12 ms` and Batch 2B-3 Seed-24 biological emergence remain post-commit priorities immediately following Wave 2B2 commit; seeds `20261226..=20261230` remain strictly sealed.)*

---

## 1. Exact Remediations for Astra R4 Blockers `B1`, `B3` & Minor `B2` Note

1. **B1 — Cache-Independent Canonical Hinge Identities & Malformed Wire Rejection (`sim-life/src/mechanics.rs`, `world-server/src/history.rs`):**
   - Added `hinge_keys: [(u8, u8, u8, bool); MAX_HINGES]` and `hinge_keys_valid: bool` (`mechanics.rs:1000`) inside heap-allocated `ActuatorEnergyState` (`size_of::<Organism>()` remains `1448` bytes; `ActuatorEnergyWire` and GNSC v15 binary wire layout are unchanged).
   - Populated `hinge_keys` from `c.hot_hinges_slice()[..nh]` and set `hinge_keys_valid = true` at `init_actuator_energy_for_cache()` (`L13099+`), `reconcile_state_with_cache()` (`L13175+`, both early-return fast path and full reconciliation path), and `restore_actuator_energy_wire()` (`L13570+`, aligned branch after validating `c`; pending-topology-reconcile branch initializes `hinge_keys_valid = false`). `invalidate_cache()` (`L9523-9528`) does **not** clear `hinge_keys` or `hinge_keys_valid`.
   - Updated `remap_survivors()` (`L9534+`): after checking `pending_remapped_hinges`, remaps surviving hinges directly from `st.hinge_keys[..old_nh]` whenever `st.hinge_keys_valid` is `true` (completely independent of `self.cache`), falling back to cache only if `self.cache` matches `(st.cache_key, st.struct_sig)`, then clearing `hinge_keys`/`hinge_keys_valid` on transition to `pending_remapped_hinges`.
   - Tightened `actuator_energy_wire()` (`L13389+`) and `restore_actuator_energy_wire()` (`L13570+`) to reject contradictory pending+active histories: non-zero `prev_leg_anc_{u_j,f}` without `legged_prev_q_anc_len`, non-zero `nh` alongside `pending_remapped_hinges`, out-of-range/duplicate node indices or `> MAX_HINGES` entries in `pending_remapped_hinges`, and simultaneous `pending_remapped_hinges` alongside `legged_prev_q_anc_len`, non-empty `prev_twist_u_j`/`prev_strut_u_j`, or non-zero `prev_edge_{u_j,f}`. Also defensively summed any leftover `prev_hinge_u_j[..nh_active]` into `lost_j` inside `reconcile_state_with_cache()`.
   - **Regression coverage:** Extended `mechanics::tests::structural_edit_energy_accounting_and_hinge_force_parity` with **Probe D1** (`mechanics.rs:50311+`: warm vs `invalidate_cache()` vs wire-restored vs restored+invalidated 8-node swimmer through tail severance + passive `0 J` and funded `1 J` steps -> bit-exact `0` delta) and **Probe D2** (`mechanics.rs:50393+`: rejects all contradictory pending+active wire probes including the `1e-6 J` active hinge probe), plus added end-to-end `history::tests::gnsc_v15_cache_invalidation_and_restore_post_severance_bit_exact_parity` (`world-server/src/history.rs:2716+`).

2. **B3 — Escrow Funding Upper Bound, SIMD Audited-Lane Coverage & Rust/Python Alignment (`verification/src/bench_r2b.rs`, `scripts/bench_ac_r2b.py`, `scratch/wave2b2_fix/test_r2b_wrapper.py`):**
   - Exported `pub const PREPAID_ESCROW_MAX_UJ: f64 = 1.0 - 1e-12;` (`sim-life/src/lib.rs:2492`) and `"work_fresh_paid_uj"` in `r2b_work_diagnostics` (`bench_r2b.rs:783`).
   - Refactored `r2b_work_closure_ok(&R2bWorkClosureInput)` (`bench_r2b.rs:1191, 1223`) and mirrored it identically in `scripts/bench_ac_r2b.py` (`L136-257, 566-588`):
     - Requires exact `timed == diag` parity across all 6 audited SIMD counters (Python raises `INVALID_JSON` if `diag_hash_matches_timed=True` and they differ).
     - Enforces `audited_ticks >= min_simd_lanes` where `min_simd_lanes = 4 * (quad_hits + quad_budget_fb + quad_other_fb) + max(8 * leg_oct_hits, leg_budget_fb + leg_other_fb)` (rejecting `215,107` and `215,111` while accepting `>= 215,112`).
     - Enforces `funded_audited_ticks <= audited_ticks` and treats `peel_only_ticks` separately from `audited_ticks` (fixing Python `L163` so legitimate `peel_only` events pass even with `audited_ticks == 0` under `!use_funded_target_slew` or when `funded_audited_ticks == audited_ticks`).
     - Enforces `(fresh_paid_ticks == 0 && fresh_paid_uj == 0) || (fresh_paid_ticks > 0 && fresh_paid_uj >= fresh_paid_ticks)` and exact available-funding upper bound `work_debited_j_sum <= (fresh_paid_uj + min(funded_audited_ticks, post_warmup_free_organisms) * PREPAID_ESCROW_MAX_UJ) * 1e-6 * (1 + (funded_audited_ticks + 1) * f64::EPSILON * 0.5)`.
     - Preserves genuine `work_closure_ok=False` failures (`diag_hash_matches_timed=False`, `unaudited > 0`, real excess, identity mismatches) as `RC=5` `BENCH_GATE_FAILED`.
   - Expanded `r2b_work_closure_rejects_any_aggregate_excess_or_unfunded_work` in `bench_r2b.rs` and `scratch/wave2b2_fix/test_r2b_wrapper.py` (31 `CASE_*_OK` summary lines across 32 distinct cases `A`–`Z`, explicitly covering Counterexample A `escrow_without_payments`, Counterexample B `missing_lane` `215107`/`215111`, `overcount`, legitimate `one_peel_only`, `simd_mismatch`, `Y` `diag_hash_fail`, `Z` `unaudited_fail`).

3. **Minor B2 Note Addressed (`sim-life/src/lib.rs`):**
   - Unified both `pass1_fund_anchored_cold` (`escrow_after = clamp_prepaid_escrow_uj(next_prepaid)`) and the ordinary live Phase 5 site (`lib.rs:33160+` via `(FundedActuation, escrow_before, escrow_after)` from `pass1_fund_prepaid_escrow` -> `compute_prepaid_tick_debit_j`) directly onto the shared helpers.

---

## 2. Fresh Binary-Tied Verification Evidence

- **Release Build & Binary (`scratch/wave2b2_fix/cargo_build_release.log` SHA `014d9246e7d5090a6ac41b90ac71fb98b1bb38f5ddb1fbee2667441f4547aeee`):** `0` compiler warnings (`BUILD_RC=0`); `target/release/verification.exe` SHA-256 = `b1dd66003c9e645e8808658cc915818e6eff787d7eb0ddb5c6c33321ca627553`.
- **Workspace Test Suite (`scratch/wave2b2_fix/cargo_test_release.log` SHA `ffb48879aedccbd60db9c7f93f4b0e4c2c16e9bc5ff23e3aef1838ae6d7bc0c0`):** **17 suites, 548 passed, 0 failed, 3 ignored, 0 warnings** (`--test-threads=1`).
- **Static & Hygiene Audits (`scratch/wave2b2_fix/disasm_unwind.log` SHA `9322ccde2497e7065a65a7ee5febdb6f13929659308f822dc51960da9822683d`, `scratch/wave2b2_fix/step0_check.json` SHA `aec457574b5312cf25e1f4b853d9b9e9e327f2cfdeb498bfcfb1ba46fad7c8f1`):**
  - `0` diff across all 6 frozen files vs `7c0d4f9` and `0` diff on `artifacts/static_audit.json`;
  - `scripts/static_audit.py --with-self-test` -> `ok: true, finding_count: 0, 235/235`; `SEALED_HITS=0`, `SQRT_HITS=0`;
  - Disasm: `FMA_WHOLE_EXE=0`, `FMA_MECHANICS=0`, `AUDITED_OCT_MONOS=4`, `NAMED_MECH_UNWIND_FNS=620`, `MAX_MECH_FRAME_BYTES=48680`, `OVER_65536_FRAMES=0`;
  - `--diagnostic-strain-cap 63` -> `CAP63_RC=1` (`0` `.gnsz`); `step0-check` -> `STEP0_RC=0`, `1T==8T` hashes (`b19399c4...`, `58bb01d8...`), zero drift, pinned legacy v9 hash `26e108ffa16122b10144380804b1c7ea67df1b3745075aeab6ae28ab6786eac4`, `124` sexual spores.
- **Clean AC Frozen `saturation-bench` (`artifacts/performance.json` SHA `08739ce2f3d3a2c73aebcb9022b934bee9c3ac7add4c87853a872c53b43504b6`, telemetry `scratch/wave2b2_fix/perf_refresh_telemetry.json` SHA `4cba4b04e33c8a115198de54263dbf84f1cbb44c88a1902ad6993f4881705512`):**
  - Attempt 7/11 `CLEAN_OK` (`BgCPU=0.79%`, `InRunPerf mean=142.99%`, `InRunDef max=7.09%`): `measured_8thread_saturated_tps = 402.5377489208529`, `max_phase_overrun_factor = 1.2450103515625`, `wall_derived_total_core_ms = 13.323316971588135 ms`, `passed = true`, readable ACLs verified.
- **Clean AC `saturation-bench-r2b` (`scratch/wave2b2_fix/performance_r2b.json` SHA `d9f08f34a9d51c1cb49b9ea609162cc9a77acad43141a32236d52f84a8e747fe`, telemetry `scratch/wave2b2_fix/performance_r2b.json.telemetry.json` SHA `95fa7cd831c6bf4031dcbff13e97bdb8a674f790e8833f6af899ad30ae9531a2`):**
  - Attempt 1/11 `BENCH_GATE_FAILED` `RC=5` (`BgCPU=1.68%`, `InRunPerf mean=144.04%`, `InRunDef max=7.61%`): `311.5765285506336 TPS`, `xpbd_core_ms = 12.6056765625 ms`, `size_of_organism_bytes = 1448`, `enable_f2_same_layer_par = true`, `work_closure_ok = true`, `diag_hash_matches_timed = true`, `post_warmup_free_organisms = 4096`, `work_fresh_paid_uj = 40134216`, `work_debited_j_sum = 40.13389576579293 <= max_debited_j = 40.138312000187646`, `work_pos_j_sum = 2.1077456847735783 <= work_debited_j_sum`, `work_audited_ticks = 215405 >= min_simd_lanes = 215112`, `0` violations/unaudited/nonfinite/zero_budget, `work_max_excess_j = 0.0`, `41934 + 175 == 42109 == 42109 + 0`, all 6 `timed_audited_* == audited_*` (`21137, 0, 1, 16320, 2551, 0`), inherited readable ACLs verified without `/reset`.
- **Expanded Wrapper Suite (`scratch/wave2b2_fix/test_r2b_wrapper.log` SHA `e095641bcb4f681501ace5a04743d5b42776d14e29d4c456a571f08bd86d91c9`):** `WRAPPER_TEST_RC=0`, `31` `CASE_*_OK` summary lines (`A`–`Z`, covering `32` scenarios).
- **Fresh Full-Flag Seed-24 `16384/2048` 40k Pilot + `inspect-world` + `provenance.json` on `b1dd6600...` (`scratch/wave2b2_fix/arm_16384_2048/`):**
  - `pilot_20261224_40000.json` SHA `7a79421e80919c72ae5ce5c597f373cd6451a6234bccfce21bb4b1762a776325`, `pilot_20261224_40000.gnsz` SHA `0ee92e3f4ed8334d54e221d814064c24bcea7ba8815ea7d82d4d0ce9c4afc614`, `inspect_ckpt.log` SHA `67198d698b3a857c107363bfd3e07c05d6a761ac0a99345ae8f43125c3b5c023`, `provenance.json` SHA `fa61e52126d8550cfa4d353834a46ab30944573d6928ae97042516314165e48f` (records producing `verification.exe` SHA `b1dd6600...`).
  - Recorded configuration: `seed = 20261224`, `ticks = 40000`, `enable_f2_same_layer_par = false` *(explicitly distinct from `saturation-bench-r2b`'s `enable_f2_same_layer_par = true`)*, `use_funded_target_slew = true`, `zero_drift = true`, `world_audit_ok = true`, all 8 elemental deltas = `"0"`, `living_water=0`, `living_organic=0`, `particle_partition=0`, `orphan=0`, `dup=0`, `work_audited_ticks = 4545012`, `158579 + 4346 == 162925 == 162925 + 0`, `work_max_excess_j = 0.0`, `total_capacity_refusals = 0` at `16384/2048`, `causal_preloaded_32` `0` violations, GNSC v15 clean (`checkpoint_provenance_notes = []`).

---

## 3. Exact 17-File Commit Scope

- 15 modified tracked files (`Cargo.lock`, `artifacts/performance.json`, `sim-life/src/land.rs`, `sim-life/src/lib.rs`, `sim-life/src/mechanics.rs`, `sim-life/src/mechanics/legged_oct_avx2.rs`, `sim-life/src/mechanics/proto3_simd.rs`, `sim-life/src/organism_wire.rs`, `sim-patho/Cargo.toml`, `sim-patho/src/host.rs`, `sim-patho/src/lib.rs`, `sim-patho/src/strain.rs`, `sim-world/src/lib.rs`, `verification/src/main.rs`, `world-server/src/history.rs`) + 2 new files (`scripts/bench_ac_r2b.py`, `verification/src/bench_r2b.rs`).
- Zero edits to frozen files, `artifacts/static_audit.json`, or sealed seeds `20261226..=20261230`.

---

## 4. Required Output Format

Begin with:
- **VERDICT:** `APPROVE_WAVE2B2_COMMIT` or `REJECT`
State clearly whether Astra R4 `B1`, `B3`, minor `B2` note, refreshed binary-tied verification evidence, and the exact 17-file commit scope pass independent inspection with zero remaining commit-blocking defects, citing verified files, hashes, and numbers.
