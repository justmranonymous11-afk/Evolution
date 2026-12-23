# REJECT-BY-DEFAULT ROUND 2 POST-FIX SYSTEMS, SIMD & SERIALIZATION REVIEW (`gpt-6.2-sol`, `xhigh`)

You previously reviewed Wave 2B2 in `C:\Users\George\.gemini\antigravity\scratch\evolution\Evolution` and returned **REJECT** citing 6 concrete blocking defects in `scratch/wave2b2_review/sol62_post_impl.md`.
**DEFAULT POSTURE REMAINS REJECT.** Independently inspect every fix, new unit test, disassembly/PE unwind output, and benchmark artifact against the repository source and fresh `verification.exe` binary before issuing a verdict.

---

## 1. Exact Intended Wave 2B2 Commit Scope (17 Files, Zero Other Dirty Tracked Files)

Modified tracked files (15):
- `Cargo.lock` (matching `sim-patho/Cargo.toml` `-1` unused `tracing` dep)
- `artifacts/performance.json` (fresh clean AC `saturation-bench` refresh tied to fresh `verification.exe`)
- `sim-life/src/land.rs`, `sim-life/src/lib.rs`, `sim-life/src/mechanics.rs`, `sim-life/src/mechanics/legged_oct_avx2.rs`, `sim-life/src/mechanics/proto3_simd.rs`, `sim-life/src/organism_wire.rs`
- `sim-patho/Cargo.toml`, `sim-patho/src/host.rs`, `sim-patho/src/lib.rs`, `sim-patho/src/strain.rs`
- `sim-world/src/lib.rs`
- `verification/src/main.rs`
- `world-server/src/history.rs`

New harness files (2):
- `verification/src/bench_r2b.rs`
- `scripts/bench_ac_r2b.py`

Frozen files (`0` diff vs `7c0d4f9`, verified):
`verification/gates.toml`, `sim-world/src/flux.rs`, `verification/src/bench.rs`, `scripts/static_audit.py`, `scripts/bench_ac.py`, `sim-life/src/mechanics/quad_avx2.rs`.

---

## 2. How Each of Your 6 R1 Blockers Was Fixed (Audit Directly in Source)

1. **R1 Blocker 1 — GNSC v15 walker checkpoint-resume panic & dropped actuator/pending state (`sim-life/src/mechanics.rs`, `sim-life/src/organism_wire.rs`, `world-server/src/history.rs`):**
   - Full `ActuatorEnergyWire` serialized in `organism_wire.rs:1583, 1659, 1727–1729, 1904–1906` preserving `legged_prev_q_anc_len`, `legged_prev_q_node_tgt`, `prev_leg_na_f`, force/energy histories (`prev_*_f`, `prev_*_u_j`), and rejecting uncommitted `pending_valid` / length-mismatched malformed wires cleanly.
   - Regression tests:
     - `sim-life/src/mechanics.rs:47945` (`gnsc_v15_legged_walker_scalar_oct_and_zero_budget_resume_continuity`)
     - `world-server/src/history.rs:2316` (`gnsc_v15_rejects_malformed_actuator_energy_wire`)
     - `world-server/src/history.rs:2510` (`gnsc_v15_active_legged_walker_history_replay_roundtrip`)

2. **R1 Blocker 2 & 3 — Audited Proto3 SIMD passive struts + pelagic ledger/fast-prep/opt-F parity (`sim-life/src/mechanics/proto3_simd.rs`, `sim-life/src/mechanics.rs`, `sim-life/src/lib.rs`):**
   - Audited Proto3 SIMD captures passive/uncoupled cross-strut `prev_strut_f` / `prev_strut_u_j` and includes them in the nonfinite check; aligns zero-budget / held-target `clamped` and `substep_work_*` accounting bit-identically with scalar.
   - Added / extended regression tests:
     - `sim-life/src/mechanics.rs:48668` (`p02_legged_oct_audited_avx2_bit_exact_scalar_parity`)
     - `sim-life/src/mechanics.rs:48988` (`p02_pelagic_audited_fast_prep_and_simd_bit_exact_scalar_parity`)
     - `sim-life/src/mechanics.rs:49282` (`closed_passive_body_substep_energy_balance_and_nsub_convergence` — verifies exact discrete First Law identity, physical decay `cum_delta_e_mech < 0` / `cum_d_phys > 0`, Axis 1 GS sweep convergence `k=2..64` down to `~7e-17 J`, and Axis 2 temporal refinement `n_sub=4,8,16` at `k=64` with `0.50x` Backward-Euler dissipation scaling)
     - `sim-life/src/mechanics.rs:49459` (`fast_prep_vs_unprepared_cpg_differential_parity`)
     - `sim-life/src/lib.rs:81514` (`opt_f_optical_cache_equivalence_static_moving_modal_and_topo_change` — now covers static, moving, modal, topology edit, `enable_f2 = false` AND `true`, and `bincode`-deserialized `Life` checkpoint cache rebuild).

3. **R1 Blocker 4 — O(1) Viral Arena refusal-cache staleness (`sim-patho/src/strain.rs`, `sim-world/src/lib.rs`):**
   - `StrainArena::strains` made private; added `strains()` and cache-invalidating `strains_mut_invalidate()` (`sim-patho/src/strain.rs:814`), and `get_mut` clears all 5 cache fields.
   - Extended `sim-world/src/lib.rs` unit test (`12063..12200`) to verify warm, deserialized, and `PruneSession` all prune & admit identically immediately after length-preserving parent detachment.

4. **R1 Blocker 5 — Seed-24 diagnostic `arena_policy` persistence & world prune trigger (`sim-patho/src/strain.rs`, `sim-patho/src/lib.rs`, `sim-world/src/lib.rs`, `world-server/src/history.rs`):**
   - Added `StrainArenaPolicy` (`sim-patho/src/strain.rs:178, 515, 522`) persisted as `arena_policy` in GNSC v15 `PathoWorldWireRef` / `PathoWorldWireOwned` (`sim-patho/src/lib.rs:105, 125, 147, 160`), leaving `legacy_v14` defaulting to `4096 / 2048`.
   - Fixed world-level field step trigger at `sim-world/src/lib.rs:2384` to `(self.patho.arena.effective_cap() * 7) / 8`.
   - Added regression test `world-server/src/history.rs:2648` (`gnsc_v15_diagnostic_viral_policy_roundtrip_and_v14_defaults`).

5. **R1 Blocker 6 — Pre-dispatch expected-vs-observed `work_unaudited_ticks` & R2B gate (`sim-life/src/lib.rs`, `verification/src/bench_r2b.rs`, `scripts/bench_ac_r2b.py`):**
   - Pre-dispatch `scratch_p5_work_expected_flags` & `scratch_p5_work_write_counts` reduced by `reduce_p5_work_ledgers()` (`sim-life/src/lib.rs:14714`) plus explicit land dispatch/write checks, catching missing (`writes == 0 || !audited`), duplicate (`writes > 1`), and unexpected (`!expected && (writes != 0 || audited)`) ledgers.
   - Added tests `sim-life/src/lib.rs:81713` (`work_ledger_reduction_catches_missing_unaudited_duplicate_and_unexpected`) and `81774` (`land_analytical_state_invariant_to_3d_rendering_mechanics`).
   - `verification/src/bench_r2b.rs:445, 607, 741–770` & `scripts/bench_ac_r2b.py:221–245` compute `diag_hash_matches_timed = h_diag == h1` and `work_closure_ok`, gating `xpbd_r2b_pass`, `passed`, and `bench_ok`.
   - `sim-world/src/lib.rs:3588, 3615, 5294` + `verification/src/main.rs:3162, 3270`: added `WorldConservationAudit` (8 elemental deltas, `living_water`, `living_organic`, `particle_partition`, `orphan_infected_hosts`, `duplicate_host_owners`, `World::audit()`) gating `pilot-taxis` `zero_drift`.

---

## 3. Fresh Binary-Tied Verification Results (All Tied to Fresh `verification.exe`)

- **Fresh Release Build:** `cargo build --release --workspace` -> `BUILD_RC=0`, `WARNING_LINES=0`.
- **Fresh Binary SHA-256:** `5D6CD3262A8932F96F5DAE03DC8FDFF5410ACC400CA0FA1FC877172C5C9E27E8` (`scratch/wave2b2_fix/exe_sha256.txt`).
- **Workspace Tests (`cargo test --release --workspace -- --test-threads=1`, `scratch/wave2b2_fix/cargo_test_release.log`):**
  - `protocol`: 7 passed, 0 failed
  - `sim-geo`: 22 passed, 0 failed
  - `sim-life`: 389 passed, 0 failed
  - `sim-patho`: 26 passed, 0 failed
  - `sim-world`: 55 passed, 0 failed, 1 ignored
  - `verification`: 15 passed (1 lib + 14 bin), 0 failed, 1 ignored
  - `world-server`: 29 passed (28 lib + 1 bin), 0 failed, 1 ignored
  - **Total: 543 passed, 0 failed, 3 ignored.**
- **Static & Source Audits:** `0` diff on all 6 frozen files vs `7c0d4f9`; `scripts/static_audit.py` -> `ok: true, finding_count: 0, self_test: 235/235` (`scratch/wave2b2_fix/static_audit.json`); `0` math-ban regex hits; `0` sealed-seed literals outside `scratch/`.
- **Fresh Disassembly & PE `.pdata` Unwind Audit (`scratch/wave2b2_fix/disasm_audit.py`, `scratch/wave2b2_fix/disasm_unwind.log`):**
  - `FMA_WHOLE_EXE=0`, `FMA_MECHANICS=0`, `AUDITED_OCT_MONOS=4`, `NAMED_MECH_UNWIND_FNS=628`, `MAX_MECH_FRAME_BYTES=48664` (`step_3d_pelagic_impl_core<32,0,0,0,false,true>`), `OVER_65536_FRAMES=0`.
- **Fresh `step0-check` (`scratch/wave2b2_fix/step0_check.json`):**
  - `sat_zero_drift=true`, `sat_cand_zero_drift=true`, `ckpt_zero_drift=true`, 1T==8T Blake3 parity, exact pinned v9 replay hashes (`26e108ffa16122b10144380804b1c7ea67df1b3745075aeab6ae28ab6786eac4`).
- **Mode-Honest Benchmarks (Strict Mode Separation; R2B Perf Close Follows Immediately After Wave 2B2 Commit):**
  1. **`saturation-bench` (`artifacts/performance.json`, sidecar `scratch/wave2b2_fix/perf_refresh_telemetry.json`, matching `exe_sha256`):**
     - `CLEAN_OK` on Attempt 1 (`BgCPU=2.22%`, `InRunDef max=7.08%`, `InRunPerf mean=141.14%`): `measured_8thread_saturated_tps = 408.40`, `xpbd = 10.0708 ms`, `wall_derived_total_core_ms = 13.505 ms`, `max_phase_overrun_factor = 1.25885`, `passed = true`.
  2. **`saturation-bench-r2b` (`scratch/wave2b2_fix/performance_r2b.json`, telemetry `performance_r2b.json.telemetry.json`, matching `exe_sha256`):**
     - Clean AC Attempt 2 (`BgCPU=2.09%`, `InRunDef <= 8%`), exited `RC=5` (`BENCH_GATE_FAILED` strictly on `xpbd_r2b_pass` / TPS prior to the post-commit R2B Perf Close pass): `measured_8thread_saturated_tps = 315.52`, `xpbd_core_ms = 11.729 ms`, `wall_derived_total_core_ms = 16.113 ms`, `xpbd_r2b_pass = false`, `passed = false`.
     - **Work-closure & determinism gates ALL PASS:** `work_closure_ok = true`, `diag_hash_matches_timed = true`, `work_closure_violations = 0`, `work_unaudited_ticks = 0`, `work_nonfinite_ticks = 0`, `timed_audited_quad_hits = 23857`, `timed_audited_leg_oct_hits = 18360`, `workload_hashes_match = true`, `world_audit_passed = true`.
- **Fresh Seed-24 (`20261224`) `16384/2048` 40k Pilot + Saved Checkpoint Reload (`scratch/wave2b2_fix/arm_16384_2048/`, `scratch/wave2b2_fix/inspect_ckpt.log`):**
  - `zero_drift = true`, `conservation_audit.world_audit_ok = true`, all 8 elemental deltas `== "0"`, `living_water_delta_umol = 0`, `living_organic_delta_umol = 0`, `particle_partition_delta_umol = 0`, `orphan_infected_hosts = 0`, `duplicate_host_owners = 0`.
  - `work_closure_violations = 0`, `work_unaudited_ticks = 0`, `work_nonfinite_ticks = 0`, `work_audited_ticks = 4,545,012`, `work_funded_audited_ticks = 162,925`, `total_capacity_refusals = 0`.
  - Saved `pilot_20261224_40000.gnsz` reloaded via `verification.exe inspect-world`: RC=0, `checkpoint_format_version = 15`, `checkpoint_provenance_notes = []`, `active_strains = 10278`, `peak_arena_occupancy = 14396`, `strain_cap = 16384`, `phase2_prune_threshold = 2048`, `zero_drift = true`.

---

## 4. Required Output Format

Begin with:
- **VERDICT:** `APPROVE_WAVE2B2_COMMIT` or `REJECT`
List:
- **Blocking Defects (if any):** only real defects verified directly in code/artifacts.
- **Non-Blocking Findings / Hygiene (if any):** including confirmation that the 17-file staging list (with `Cargo.lock` + `artifacts/performance.json` + 2 new R2B harness files) is clean, and note `saturation-bench` vs `saturation-bench-r2b` scope honestly (confirming whether R2B performance close can cleanly proceed as the immediate post-commit follow-up).
- **Verified R2 Evidence:** what you directly verified in files and artifacts.
