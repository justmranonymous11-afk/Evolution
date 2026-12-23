# REJECT-BY-DEFAULT ROUND 6 DELTA VERIFICATION REVIEW (`gpt-6.3-astra`, `xhigh`)

In `scratch/wave2b2_review/astra63_r5.md`, `B2`, `B3` escrow ceiling, `B1` malformed-wire rejection, Warm-up Attribution, full 40k Seed-24 conservation (`7a79421e...` / `0ee92e3f...`), release build/tests, and the exact 17-file commit scope already PASSED independent verification. Only two targeted items blocked commit: **B1 pending-topology replay + history fixture slew enablement** and **B3 exact legged-oct lane coverage + budget-fallback funding bound + Python `u64` counter bounds** (plus stale `scratch/wave2b2_fix/exe_sha256.txt`).

All remaining R5 items have been fixed, rebuilt into `target/release/verification.exe` (`34c11175...`, `0` compiler warnings), and freshly re-verified across the full test suite, static/disassembly checks, clean AC benchmarks, 37-group / 40-subcase wrapper tests, `exe_sha256.txt`, and fresh Seed-24 `pilot-taxis` + `inspect-world` + `provenance.json`.

**SCOPE-LOCK FOR FAST CONVERGENCE:**
- **Strictly verify ONLY:** (1) the B1 pending-topology fix & active-slew history regression, (2) the B3 legged-oct coverage / budget-fallback bound / Python `u64` counter bounds, and (3) the refreshed SHA-256s and clean 17-file commit scope.
- **Do NOT** re-run the 35-minute 40k Seed-24 simulation (the pilot output hashes `7a79421e...` / `0ee92e3f...` are unchanged and freshly bound in `provenance.json` to `34c11175...`, and `step0-check` hashes `d4c98361...` / `b19399c4...` / `58bb01d8...` are bit-identical), and do not invent unrelated synthetic wrapper-fuzzing games outside R5's two specified items if B1, B3, and real invariants pass. Still remain **reject-by-default** on any genuine bug in B1 or B3.

*(R2B Performance Close `308.73 -> >= 400 TPS` / `xpbd 12.55 -> <= 10.12 ms` and Batch 2B-3 Seed-24 emergence execute immediately after Wave 2B2 commit; seeds `20261226..=20261230` remain strictly sealed.)*

---

## 1. Exact Remediations for Astra R5 Items

1. **B1 — Pending-Topology Reconciliation, Unreconstructable Serialization/Restore Rejection & Active-Slew History Fixture:**
   - **`sim-life/src/lib.rs:13644` (`Organism::sever_limb_with_map`):** Added `self.mechanics.reconcile_actuator_energy(&self.graph, built_before);` immediately before `self.graph.sever_edge_with_map(child_node_idx)`, ensuring any pending revision or growth edit reconstructs `hinge_keys` prior to severance.
   - **`sim-life/src/mechanics.rs:13518` (`actuator_energy_wire`):** Immediately after computing `aligned`, if `!aligned && st.pending_remapped_hinges.is_none()`, returns `Err("unreconciled topology edit at serialization boundary; call reconcile_actuator_energy")` so unreconciled pending revision/growth states can never serialize an unreconstructable wire.
   - **`sim-life/src/mechanics.rs:13707` (`restore_actuator_energy_wire`):** Inside `if wire.pending_topology_reconcile`, rejects `wire.pending_remapped_hinges.is_none()` with `Err("pending_topology_reconcile without pending_remapped_hinges is unreconstructable")`.
   - **Regression tests:**
     - `mechanics::tests::structural_edit_energy_accounting_and_hinge_force_parity` **Probe D3 (`mechanics.rs:50469+`):** verifies unreconciled `gr.revision` bump fails `actuator_energy_wire`, `pending_topology_reconcile = true` with `pending_remapped_hinges = None` fails `restore_actuator_energy_wire`, and after `reconcile_actuator_energy` (`hinge_keys_valid == true`), serialization + restore (`hinge_keys_valid == true`) + `remap_survivors` match bit-for-bit.
     - `history::tests::gnsc_v15_cache_invalidation_and_restore_post_severance_bit_exact_parity` (`world-server/src/history.rs:2716+`): explicitly sets `w.life.use_funded_target_slew = true;` and `w.life.use_prepaid_stroke_escrow = true;` (`L2862, L2922`), decodes v15 wire directly to assert `nh >= 4` and positive `prev_hinge_u_j > 0.0`, and verifies ALL THREE cases — **(1) aligned**, **(2) pending revision bump** (`pack` fails unreconciled -> passes bit-exactly after `refresh_biomech_cache()`), and **(3) pending `7 -> 8` growth** (`pack` fails unreconciled -> passes bit-exactly after `refresh_biomech_cache()`) — produce byte-identical post-cut `Organism` and bit-exact passive `0 J` and funded `1 J` trajectories across `warm`, `invalidate_cache()`, and GNSC v15 restored copies.

2. **B3 — Exact Legged-Oct Coverage, Budget-Fallback Funding Bound & Python `u64` Domain:**
   - **`verification/src/bench_r2b.rs:1291-1330` (`r2b_work_closure_ok`):**
     - Enforces `oct_parity_ok = audited_leg_oct_hits > 0 || leg_fallbacks % 8 == 0` and exact `min_oct_batches = max(audited_leg_oct_hits, ceil((audited_leg_oct_hits + leg_fallbacks) / 8))` (`8 * min_oct_batches + 4 * quad_dispatches` <= `audited_ticks`, checked with overflow-safe `checked_*`).
     - Enforces `budget_fallback_funded_ok = audited_leg_oct_budget_fallbacks <= funded_audited_ticks`.
   - **`scripts/bench_ac_r2b.py` (`L33`, `L217-260`, `L566+`):**
     - Constrains `_req_nonneg_int` strictly to `[0, (1 << 64) - 1]` (`U64_MAX`), rejecting `2**64` on any counter (`work_audited_ticks`, `work_fresh_paid_uj`, etc.).
     - Mirrors `oct_parity_ok`, `8 * max(H, (H + F + 7) // 8)` + quad lanes `<= audited_ticks + unaudited` (`<= audited_ticks` in `work_upper_ok`), and `all_leg_budget_fb <= funded_audited + unaudited` (`<= funded_audited` in `work_upper_ok` and `work_ok`), while preserving `RC=5` `BENCH_GATE_FAILED` on genuine closure failures.
   - **Regression tests:** `r2b_work_closure_rejects_any_aggregate_excess_or_unfunded_work` (`bench_r2b.rs:1188+`) and `scratch/wave2b2_fix/test_r2b_wrapper.py` (Cases `AA`–`AF` covering `111,983` oct fallbacks short vs exact `215,408`, `215,112 / 111,690`, `84,560 / 1 / 8`, `hits=0` non-mult-8 fallback, `42,110 > 42,109` budget fallbacks, `0`-funded peel with `2,551` budget fallbacks, and `2**64` overflow).

---

## 2. Refreshed Binary-Tied Verification Evidence

- **Executable & `exe_sha256.txt`:** `target/release/verification.exe` SHA-256 = `34c11175a25fc8941926b3e304dd5144b096ce9d66a099aeb511320ae9ff0dd3`; `scratch/wave2b2_fix/exe_sha256.txt` SHA-256 = `a7cb68cf511d7cda0ab6413a915bcdacef1daaf3f5688a9f43ddc3539716e59e`.
- **Build & Workspace Tests (`cargo_build_release.log` `014d9246e7d5090a6ac41b90ac71fb98b1bb38f5ddb1fbee2667441f4547aeee`, `cargo_test_release.log` `41ff1cda5f3efa3d8c3f67cb2accde01b61a71c86b789df637ae0253f8672b8c`):** `0` compiler warnings, **17 suites, 548 passed, 0 failed, 3 ignored, 0 warnings**.
- **Static / Disasm / Cap-63 / `step0-check`:** `FROZEN_DIFF=0` across all 6 frozen files vs `7c0d4f9` and `artifacts/static_audit.json`; `static_audit.py --with-self-test` -> `0` findings, `235/235`; `SEALED_HITS=0`, `SQRT_HITS=0`; `disasm_unwind.log` (`7db3b6f940596cb44808c23084e728a49ebaa71ecb92b69a9d4a36e978ecc445`): `FMA_WHOLE_EXE=0`, `FMA_MECHANICS=0`, `AUDITED_OCT_MONOS=4`, `NAMED_MECH_UNWIND_FNS=621`, `MAX_MECH_FRAME_BYTES=48680`, `OVER_65536_FRAMES=0`; `--diagnostic-strain-cap 63` -> `RC=1`, `0` `.gnsz`; `step0_check.json` (`c561b8698ac3a33c679412456e9d09ec5a1b6231c67804e8dd91a63ffe0b453b`): `STEP0_RC=0`, identical `1T==8T` hashes, pinned legacy v9 hash `26e108ffa161...`, `124` sexual spores, zero drift.
- **Clean AC Benchmarks (zero contended leftovers in `artifacts/` or `scratch/`):**
  - `artifacts/performance.json` (`9f230f449ede19c8b522a3cc8f869d804817ca4d33b1167b2a37414ced4d69bd`, telemetry `7122c2043981930629fb51f7c978a2b53694f2636bcb7dae869005de102cbd7c`): Attempt 10/11 `CLEAN_OK` (`InRunDefMax=0.00%`, `BgCPU=1.55%`, `InRunPerf mean=142.74%`): `402.8005 TPS`, `13.4957 ms` wall-derived total core ms, `passed=true`.
  - `scratch/wave2b2_fix/performance_r2b.json` (`2adf87a642e671c753f03476c75e77ba781282a89b7fe514bd12362335f3afa6`, telemetry `1b20ecccbd83f1ec8ec16b254472b5b74fca6c5466fcf4da72f1834d7ebc4e2a`): Attempt 1/11 `BENCH_GATE_FAILED` `RC=5` (`InRunDefMax=7.55%`, `BgCPU=1.17%`, `InRunPerf mean=143.41%`): `308.7310 TPS`, `xpbd_core_ms=12.5455 ms`, `size_of_organism_bytes=1448`, `enable_f2_same_layer_par=true`, `work_closure_ok=true`, `work_fresh_paid_uj=40134216`, `work_debited_j_sum=40.133896 J <= max_debited_j=40.138312 J`, `work_audited_ticks=215405 >= min_simd_lanes=215112`, `audited_leg_oct_budget_fallbacks=2551 <= funded_audited_ticks=42109`, all 6 `timed==diag` counters matching, readable inherited ACLs.
- **Expanded Wrapper Suite (`scratch/wave2b2_fix/test_r2b_wrapper.log` `d2643d7ca3fb579913ef0397f9a60247cd3cffedcaef661a17fb148f71493509`):** `WRAPPER_TEST_RC=0`, `37` `CASE_*_OK` summary lines (`A`–`AF`, `40` sub-cases).
- **Seed-24 `16384/2048` 40k Pilot + `inspect-world` + `provenance.json` (`scratch/wave2b2_fix/arm_16384_2048/`):**
  - `pilot_20261224_40000.json` (`7a79421e80919c72ae5ce5c597f373cd6451a6234bccfce21bb4b1762a776325`), `pilot_20261224_40000.gnsz` (`0ee92e3f4ed8334d54e221d814064c24bcea7ba8815ea7d82d4d0ce9c4afc614`), `inspect_ckpt.log` (`67198d698b3a857c107363bfd3e07c05d6a761ac0a99345ae8f43125c3b5c023`), `provenance.json` (`5849b09837960f365c93cbc5d946f84e81dafbca36e54d3bbcdf9d59f06c30be`, binding producing `verification.exe` `34c11175...`), `enable_f2_same_layer_par=false`, exact `0` drift, `0` violations, `0` refusals, readable ACLs.

---

## 3. Exact 17-File Commit Scope

15 modified tracked files (`Cargo.lock`, `artifacts/performance.json`, `sim-life/src/land.rs`, `sim-life/src/lib.rs`, `sim-life/src/mechanics.rs`, `sim-life/src/mechanics/legged_oct_avx2.rs`, `sim-life/src/mechanics/proto3_simd.rs`, `sim-life/src/organism_wire.rs`, `sim-patho/Cargo.toml`, `sim-patho/src/host.rs`, `sim-patho/src/lib.rs`, `sim-patho/src/strain.rs`, `sim-world/src/lib.rs`, `verification/src/main.rs`, `world-server/src/history.rs`) + 2 new files (`scripts/bench_ac_r2b.py`, `verification/src/bench_r2b.rs`). Zero edits to frozen files, `artifacts/static_audit.json`, or sealed seeds `20261226..=20261230`.

---

## 4. Required Output Format

Begin with:
- **VERDICT:** `APPROVE_WAVE2B2_COMMIT` or `REJECT`
State concisely whether R5 `B1`, R5 `B3`, refreshed evidence hashes, and the 17-file commit scope pass independent inspection with zero remaining commit-blocking defects.
