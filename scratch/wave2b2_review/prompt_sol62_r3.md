# REJECT-BY-DEFAULT ROUND 3 POST-FIX SYSTEMS, SIMD & SERIALIZATION REVIEW (`gpt-6.2-sol`, `xhigh`)

You previously reviewed Wave 2B2 in `C:\Users\George\.gemini\antigravity\scratch\evolution\Evolution` and returned **REJECT** citing 4 blocking defects and 1 sidecar hygiene item in `scratch/wave2b2_review/sol62_r2.md`.
**DEFAULT POSTURE REMAINS REJECT.** Independently inspect every fix, new unit test, CLI negative test, disassembly/PE unwind output, benchmark artifact, and fresh `verification.exe` binary before issuing a verdict.

---

## 1. Exact Intended Wave 2B2 Commit Scope (17 Files, Zero Other Dirty Tracked Files)

Modified tracked files (15):
- `Cargo.lock` (`-1` line dropping unused `tracing` from `sim-patho`)
- `artifacts/performance.json` (fresh clean AC `--mode saturation-bench` tied to fresh `verification.exe`)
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

## 2. How Each Sol R2 Blocker + Sidecar Item Was Fixed (Audit Directly in Source)

1. **R2 Blocker 1 — Unvalidated CLI/setter `diagnostic_cap_override` / `diagnostic_phase2_threshold_override` (`sim-patho/src/strain.rs`, `verification/src/main.rs:2940-2947`, `world-server/src/history.rs:2651-2658`):**
   - Made `diagnostic_cap_override` and `diagnostic_phase2_threshold_override` private inside `StrainArenaPolicy`; added `validate_policy` and `try_set_diagnostic_cap_overrides` (validating before committing state; `restore_policy` delegates cleanly to `try_set_diagnostic_cap_overrides`).
   - Updated `verification/src/main.rs` `pilot-taxis` (`?` error return before running/writing) and `world-server/src/history.rs` test caller.
   - **Fresh CLI negative proof (`scratch/wave2b2_fix/bad_cap63.log`):** `verification.exe pilot-taxis --ticks 1 --seeds 1 --start-seed 98 --diagnostic-strain-cap 63 --save-ckpt scratch/wave2b2_fix/bad_cap63 --out scratch/wave2b2_fix/bad_cap63` exited **`RC=1`** with `Error: invalid diagnostic_cap_override in StrainArenaPolicy` and wrote **`0` `.gnsz` files**.

2. **R2 Blocker 2 — Refusal cache stale after policy edit + misreported `linear_extinct_retained` (`sim-patho/src/strain.rs`):**
   - Added `clean_prune_policy`, `cached_linear_extinct_retained`, `cached_linear_valid`, `clear_clean_prune_shortcut`, and `invalidate_clean_prune_cache` across `StrainArena`, `StrainArena::get_mut` (borrow-safe pre-invalidation), and `PruneSession`; fixed `record_capacity_refusal` fast path to track & report exact `linear_extinct_retained`.
   - New regression test `strain::tests::policy_validation_and_64_64_to_64_63_linear_refusal_cache_parity` (`sim-patho`) directly exercises invalid policy rejection, exact `1` linear / `0` branching refusal counts at `64/64`, and threshold edit `64 -> 63` admitting ID `65` identically across warm, cloned-refused, and `restore_policy` arenas.

3. **R2 Blocker 3 — Audited Proto3 SIMD missing scalar `substep_work_pos_j` / `substep_work_net_j` (`sim-life/src/mechanics.rs`, `sim-life/src/mechanics/proto3_simd.rs`):**
   - Added `pub substep_work_pos_j: f64` and `pub substep_work_net_j: f64` to `LaneWorkLedger`; populated them in scalar pelagic (`!p_enforce_budget` and enforced loops from `trial.audit`), legged oct, and legged scalar paths.
   - Extended TLS-allocated `Proto3AuditBuf<LANES>` with `substep_work_{pos,net}_j` and `run_{hydro,hinge,strut}_u_j`; added `#[inline(never)]` `audit_substep_work_all` invoked inside `if AUDIT` on EVERY accepted substep `0..N_SUB` (regardless of `any_changed_mask`) using ascending constraint-source 2-pointer merges (`gs`/`jac` edges, `H3`/`H5Pair` hinges, `gs`/`jac` struts + unvisited resets) matching scalar floating-point evaluation order to 0 ULP, plus nonfinite guard & `commit_final_substep_forces_direct` ledger output.
   - Extended `p02_pelagic_audited_fast_prep_and_simd_bit_exact_scalar_parity` (AVX2 quad + SSE2 `step_3d_pelagic_pair_cpg_bounds_audited` + `preloaded_zero_hold` asserting `act_work_pos_j == 0 && substep_work_pos_j > 0`) and `p02_legged_oct_audited_avx2_bit_exact_scalar_parity` to assert `.to_bits()` parity on `substep_work_pos_j` and `substep_work_net_j`.

4. **R2 Blocker 4 — Sealed seed in land regression (`sim-life/src/lib.rs:81791`):**
   - Replaced `Life::new(20261226, &mut led)` with `Life::new(20261224, &mut led)` in `land_analytical_state_invariant_to_3d_rendering_mechanics`. Explicit relative source scan (`protocol`, `sim-geo`, `sim-life`, `sim-patho`, `sim-world`, `world-server`, `verification/src`, `scripts`) returned **`0` hits**.

5. **R2 Non-Blocking Sidecar Hygiene (`scripts/bench_ac_r2b.py:186-268`):**
   - Added `in_run_perf`, `in_run_def`, `in_run_util`, `checks`, and POST line `InRunPerf`/`InRunDef` telemetry matching `scripts/bench_ac.py` (present in `scratch/wave2b2_fix/performance_r2b.json.telemetry.json`).

---

## 3. Fresh Binary-Tied Verification Results (Tied to Fresh `verification.exe`)

- **Fresh Release Build:** `cargo build --release --workspace` -> `BUILD_RC=0`, `BUILD_WARNING_LINES=0`.
- **Fresh Binary SHA-256:** `0A25E0FD7E9AE6CBB74484183E93A83A30377FBACEC6760CE59023B73775A197` (`scratch/wave2b2_fix/exe_sha256.txt`).
- **Workspace Tests (`cargo test --release --workspace -- --test-threads=1`, `scratch/wave2b2_fix/cargo_test_release.log`):**
  - `protocol`: 7 passed, 0 failed
  - `sim-geo`: 22 passed, 0 failed
  - `sim-life`: 389 passed, 0 failed
  - `sim-patho`: 27 passed, 0 failed
  - `sim-world`: 55 passed (+1 bin = 56), 0 failed, 1 ignored
  - `verification`: 14+1 = 15 passed, 0 failed, 1 ignored
  - `world-server`: 28+1 = 29 passed, 0 failed, 1 ignored
  - **Total: 544 passed, 0 failed, 3 ignored.**
- **Static & Source Audits:** `0` diff on all 6 frozen files vs `7c0d4f9`; `scripts/static_audit.py` -> `ok: true, finding_count: 0, self_test: 235/235` (`scratch/wave2b2_fix/static_audit.json`); `0` `.sqrt(` hits in sim crates; `0` sealed-seed literals across source paths.
- **Fresh Disassembly & PE `.pdata` Unwind Audit (`scratch/wave2b2_fix/disasm_audit.py`, `scratch/wave2b2_fix/disasm_unwind.log`):**
  - `DUMPBIN_RC=0`, `FMA_WHOLE_EXE=0`, `FMA_MECHANICS=0`, `AUDITED_OCT_MONOS=4`, `NAMED_MECH_UNWIND_FNS=632`, `MAX_MECH_FRAME_BYTES=48680`, `OVER_65536_FRAMES=0`.
- **Fresh `step0-check` (`scratch/wave2b2_fix/step0_check.json`, `--ckpt target/astra63_replay_b0_30/pilot_20261130_40000.gnsz`):**
  - `sat_zero_drift=true`, `sat_cand_zero_drift=true`, `ckpt_zero_drift=true`, 1T==8T Blake3 parity (`b19399c4...`, `58bb01d8...`), exact pinned v9 replay hashes (`26e108ffa16122b10144380804b1c7ea67df1b3745075aeab6ae28ab6786eac4`), `ckpt_woken_sexual_spores_preserved=124`.
- **Fresh Clean AC Benchmarks (Matching `exe_sha256`):**
  1. **`saturation-bench` (`artifacts/performance.json`, sidecar `scratch/wave2b2_fix/perf_refresh_telemetry.json`):**
     - `CLEAN_OK` Attempt 5 (`BgCPU=1.30%`, `InRunPerf mean=140.71%`, `InRunDef max=7.51%`, all 8 `checks=true`): `measured_8thread_saturated_tps = 404.51`, `xpbd = 10.0169 ms` (`overrun = 1.25212 <= 1.5`), `measured_total_core_ms = 13.4383 ms`, `wall_derived_total_core_ms = 13.4844 ms`, `passed = true`.
  2. **`saturation-bench-r2b` (`scratch/wave2b2_fix/performance_r2b.json` + `.telemetry.json`):**
     - Clean AC Attempt 3 (`BgCPU=1.19%`, `InRunPerf mean=141.46%`, `InRunDef max=0.0%`, all 8 `checks=true`, `in_run_perf`/`in_run_def`/`in_run_util`/`checks` logged), exited `RC=5` (`BENCH_GATE_FAILED` strictly on perf gate prior to post-commit R2B Perf Close): `measured_8thread_saturated_tps = 305.90`, `xpbd_core_ms = 12.5572 ms`, `measured_total_core_ms = 16.9592 ms`, `wall_derived_total_core_ms = 17.0040 ms`, `size_of_organism_bytes = 1448`.
     - Work-closure & determinism ALL PASS: `work_closure_ok = true`, `diag_hash_matches_timed = true`, `work_closure_violations = 0`, `work_unaudited_ticks = 0`, `work_nonfinite_ticks = 0`, `work_max_excess_j = 0.0`, `work_audited_ticks = 215405`, `work_funded_audited_ticks = 42109`, `timed_audited_quad_hits = 23857`, `timed_audited_leg_oct_hits = 18360`, `workload_hashes_match = true`, `world_audit_passed = true`.
- **Fresh Full-Flag Seed-24 (`20261224`) `16384/2048` 40k Pilot + `inspect-world` (`scratch/wave2b2_fix/arm_16384_2048/pilot_20261224_40000.{json,gnsz}`, `scratch/wave2b2_fix/inspect_ckpt.log`):**
  - `use_funded_target_slew = true`, `zero_drift = true`, `conservation_audit.world_audit_ok = true`, `elemental_zero_drift = true`, all 8 elemental deltas `== "0"`, `living_water_delta_umol = 0`, `living_organic_delta_umol = 0`, `particle_partition_delta_umol = 0`, `orphan_infected_hosts = 0`, `duplicate_host_owners = 0`.
  - `work_closure_violations = 0`, `work_unaudited_ticks = 0`, `work_nonfinite_ticks = 0`, `work_max_excess_j = 0.0`, `work_audited_ticks = 4,545,012`, `work_funded_audited_ticks = 162,925`, `audited_quad_hits = 971,281`, `audited_quad_budget_fallbacks = 0`, `total_capacity_refusals = 0`.
  - `inspect-world` on `pilot_20261224_40000.gnsz`: RC=0, `checkpoint_format_version = 15`, `checkpoint_provenance_notes = []`, `active_strains = 10278`, `peak_arena_occupancy = 14396`, `strain_cap = 16384`, `phase2_prune_threshold = 2048`, `zero_drift = true`.

---

## 4. Required Output Format

Begin with:
- **VERDICT:** `APPROVE_WAVE2B2_COMMIT` or `REJECT`
List:
- **Blocking Defects (if any):** only real defects verified directly in code/artifacts.
- **Non-Blocking Findings / Hygiene (if any):** confirm clean 17-file commit readiness and R2B Performance Close readiness (`xpbd_core_ms = 12.5572 ms -> <= 10.12 ms`, `TPS >= 400`).
