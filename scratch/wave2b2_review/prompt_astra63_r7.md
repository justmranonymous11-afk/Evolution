# REJECT-BY-DEFAULT ROUND 7 DELTA VERIFICATION REVIEW (`gpt-6.3-astra`, `xhigh`)

In `scratch/wave2b2_review/astra63_r6.md`, you already returned `APPROVE_WAVE2B2_COMMIT` on Wave 2B2 (`B1`, `B2`, `B3`, conservation, and the exact 17-file commit scope). Right before commit, `gpt-6.2-sol` R6 raised **3 targeted systems defects**, all 3 of which have now been fixed, covered by unit/GNSC/wrapper regressions, rebuilt into `target/release/verification.exe` (`12fbab21cacd9e5c578cfe075e9c022d304010268fb1dff6715257ea6c679958`, `0` compiler warnings), and freshly re-verified end-to-end across all tests, audits, clean AC benchmarks, the expanded wrapper suite, and a fresh Seed-24 `16384/2048` 40k pilot + `inspect-world` + `provenance.json`.

**SCOPE-LOCK FOR FAST CONVERGENCE:**
- **Strictly verify ONLY:** (1) the 3 post-R6 fixes (`mechanics.rs` key-matched hinge reconciliation on additive root-branching growth + `history.rs` GNSC v15 regression, `lib.rs` post-ledger-transfer reconciliation in `sever_limb_with_map` + atomicity regression, and `bench_ac_r2b.py` missing-payload telemetry safety + `test_r2b_wrapper.py` Cases `AG`/`AH`), (2) that none of those 3 fixes broke `B1`/`B2`/`B3` invariants or conservation, and (3) the refreshed `12fbab21...` SHA-256 table and exact 17-file commit scope.
- **Do NOT** re-run the 35-minute 40k Seed-24 pilot (`provenance.json` binds `12fbab21...` directly to the fresh Seed-24 outputs, and `step0-check` hashes `d4c98361...` / `b19399c4...` / `58bb01d8...` are bit-identical), and still remain **reject-by-default** on any real bug in the 3 post-R6 fixes or their invariants.

*(R2B Performance Close `>= 400 TPS / xpbd <= 10.12 ms` and Batch 2B-3 Seed-24 emergence execute immediately after Wave 2B2 commit; seeds `20261226..=20261230` remain strictly sealed.)*

---

## 1. Exact Post-R6 Fixes & Regressions (`321e134` working tree)

1. **Key-Matched Hinge Reconciliation on Additive Growth (`sim-life/src/mechanics.rs:13267-13314` & `world-server/src/history.rs:2986-3242`):**
   - In `Mechanics::reconcile_state_with_cache`'s non-remapped `else` branch, when `st.hinge_keys_valid` is `true`, each new `hot[idx]` (`0..nh`) now matches by `(hh.a, hh.b, hh.c, hh.unsigned_3d)` against `st.hinge_keys[..old_nh]` using `used = [false; MAX_HINGES]` (preserving matched `(prev_hinge_target, prev_hinge_u_j, prev_hinge_f)`, initializing newly added hinges to rest target `p0`/`phi_rest`, and crediting any unmatched old hinges' finite positive `prev_hinge_u_j` to `lost_j`), falling back to index order only when `!st.hinge_keys_valid`.
   - Covered by `mechanics::tests::root_branching_growth_preserves_chain_hinge_history_by_key` (`mechanics.rs:50566-50717`) and `history::tests::gnsc_v15_root_branching_growth_preserves_chain_hinge_key_and_cut_parity` (`history.rs:2986-3242`) on a 3-node chain (`0 -> 1 -> 2`) growing a 2nd child at root `0` (`slot 0 -> slot 1` key shift, unreconciled `pack` rejected, post-reconcile v15 wire & warm/invalidated/restored severance trajectories bit-identical with zero balance violations).

2. **Exception-Safe Pre-Severance Reconciliation (`sim-life/src/lib.rs:13644-13649`):**
   - Moved `self.mechanics.reconcile_actuator_energy(&self.graph, built_before);` strictly AFTER `if lost > 0 { ledger.transfer(Pool::Living, Pool::Detritus, Species::Organic, lost)?; }` inside `Organism::sever_limb_with_map`.
   - Covered by `competition_tests::sever_limb_with_map_ledger_error_leaves_graph_and_mechanics_unmutated` (`lib.rs:74582-74667`), proving an active pending topology revision + failed ledger transfer leaves BOTH `graph` AND `mechanics` (`actuator_state_bit_eq`, `last_structural_energy_loss_j`, `pos`, `velocity`) bit-exact unmutated, followed by clean success on funded retry.

3. **Missing-Payload & Full TOCTOU + Cleanup Telemetry Safety (`scripts/bench_ac_r2b.py` `e79eb895...` & `scratch/wave2b2_fix/test_r2b_wrapper.py`):**
   - Uses a single `try: st = payload_path.stat() except OSError:` + `stat.S_ISREG(st.st_mode)` (`bytes=missing` / `not_regular`), sets `attempt_rec["outcome"]` on `CHILD_FAILED` and `BATTERY_TRANSITION_DURING_RUN`, handles `not payload_exists` -> `INVALID_JSON` (`exit_code = 1`) sidecar + stderr message, reads `payload_raw = payload_path.read_bytes()` once inside `(OSError, json.JSONDecodeError, ...)` parsing with `_reject_json_constant` and hashing `raw_bytes` directly, AND uses exclusive `"xb"` creation with post-open-only unlink cleanup across both `_promote_bytes_inherited_acl` and `_save_unique_contended_bytes` (zero post-read `payload_path` accesses, zero deletion of unowned pre-existing files on `PermissionError`).
   - Covered by `CASE_AG_OK`, `CASE_AH_OK`, `CASE_AI_OK`, `CASE_AJ_OK`, and `CASE_AK_OK` across `42` `CASE_*_OK` groups (`A`–`AK`).

---

## 2. Refreshed Binary-Tied Verification Evidence (`12fbab21...`)

- **Executable & Build/Test Logs:**
  - `target/release/verification.exe`: `12fbab21cacd9e5c578cfe075e9c022d304010268fb1dff6715257ea6c679958`
  - `scratch/wave2b2_fix/exe_sha256.txt`: `e1414d96c03f59b9524d36506d67c58c12b92640667ce5a4c72d8d6409bebfe0`
  - `scratch/wave2b2_fix/cargo_build_release.log`: `f39c148ebff4a8953f7ce8a1913b3ae0d260d0f5da53ba67495d2e8fabfebc01` (`0` warnings)
  - `scratch/wave2b2_fix/cargo_test_release.log`: `8581ab3411596d7e72275ee7fb8b7111d8e5c9c1504bf57a233d47020c8765e7` (**17 suites, 551 passed, 0 failed, 3 ignored, 0 warnings**)
- **Static / Disasm / Cap-63 / `step0-check`:**
  - `FROZEN_DIFF=0` vs `7c0d4f9` and `artifacts/static_audit.json`; `static_audit.py --with-self-test` (`0` findings, `235/235`); `SEALED_HITS=0`, `SQRT_HITS=0`.
  - `scratch/wave2b2_fix/disasm_unwind.log` (`b6db2c13b876d5e0a37c141c1f15cc9b353d0e2fb5f7f9165a219a74c35aaa15`): `FMA_WHOLE_EXE=0`, `FMA_MECHANICS=0`, `AUDITED_OCT_MONOS=4`, `NAMED_MECH_UNWIND_FNS=621`, `MAX_MECH_FRAME_BYTES=48680`, `OVER_65536_FRAMES=0`.
  - `--diagnostic-strain-cap 63`: `RC=1`, `0` `.gnsz`; `scratch/wave2b2_fix/step0_check.json` (`af739b2c8c5e4615daa9a96de842395a19d0ca182583e8528a6e0b5b70ecb145`): `STEP0_RC=0`, `1T==8T` bit-exact (`b19399c4...` / `58bb01d8...`), pinned v9 hash `26e108ffa161...`, `124` sexual spores, zero drift.
- **Clean AC Benchmarks & Wrapper Log:**
  - `artifacts/performance.json` (`4dc4068946970c4cded45d25ff3a04d5c5e1dc216914c0227e26cffe0a853851`), `scratch/wave2b2_fix/perf_refresh_telemetry.json` (`76f745a197698941cb2c661abbebde231844c6b9b74dfc5f82a5f655c12a788f`): Attempt 1/6 `CLEAN_OK` (`InRunDefMax=0.00%`, `BgCPU=1.19%`, `InRunPerf mean=143.10%`): `402.4441 TPS`, `xpbd_ms = 10.0303 ms`, `wall_derived_total_core_ms = 13.4405 ms`, `passed=true`, readable ACLs, zero contended leftovers.
  - `scratch/wave2b2_fix/performance_r2b.json` (`4ffeb1a5d7aea597e1f38c32575679afdccae14f2a7d54b0f34a407f5cc8b301`), `scratch/wave2b2_fix/performance_r2b.json.telemetry.json` (`7d54a6e56125264ebf0cba3d7b0fecd832d2adcbf33304c9650d0ae2cf871389`): `RC=5` `BENCH_GATE_FAILED` (`306.8926 TPS`, `xpbd_core_ms=12.5959 ms`), `work_closure_ok=true`, `diag_hash_matches_timed=true`, `work_fresh_paid_uj=40134216`, `work_debited_j_sum=40.133896 J`, `work_audited_ticks=215405 >= min_simd_lanes=215112`, `audited_leg_oct_budget_fallbacks=2551 <= 42109`, readable inherited ACLs without `/reset`.
  - `scratch/wave2b2_fix/test_r2b_wrapper.log` (`be1243e2897156930acd2bf9cff966663c420630205239f828c3f6bbf87bb9b0`): `WRAPPER_TEST_RC=0`, `42` `CASE_*_OK` lines (`A`–`AK`).
- **Fresh Seed-24 `16384/2048` 40k Pilot + `inspect-world` + `provenance.json` (`scratch/wave2b2_fix/arm_16384_2048/`):**
  - `provenance.json` (`4bbd214dd782325ddb2bebb7880f7ce3d74d6ee3961a4cbbe45a1616c176aae7`), `pilot_20261224_40000.json` (`2d86237180da58be1ec2056147394611e360fb09ce0e18a95f3ccd8200fade65`), `pilot_20261224_40000.gnsz` (`b217a299c695a68751ab1d32ee6c2b51e3fd00df8a5f2237617b3fcc1fa0ed6c`), `inspect_ckpt.log` (`ff56aedd72b4bfe23f13dea066450a913ac67cbb7615d9392dc61fe47c620e77`), `pilot.log` (`af0bf0a00675424b4400c4fe856f13f06b7e4a53ad1a515d2929b548de972584`).
  - Fixing Sol R6 #1 genuinely changed evolutionary trajectory on root-branching 3-node organisms while preserving **exact `0` drift** across all 8 elemental invariants, `0` work violations (`4,529,052` audited ticks), `0` capacity refusals (`10,678` active strains, `14,393` peak occupancy), `enable_f2_same_layer_par=false`, and `checkpoint_format_version = 15`.

---

## 3. Exact 17-File Commit Scope

15 modified tracked files (`Cargo.lock`, `artifacts/performance.json`, `sim-life/src/land.rs`, `sim-life/src/lib.rs`, `sim-life/src/mechanics.rs`, `sim-life/src/mechanics/legged_oct_avx2.rs`, `sim-life/src/mechanics/proto3_simd.rs`, `sim-life/src/organism_wire.rs`, `sim-patho/Cargo.toml`, `sim-patho/src/host.rs`, `sim-patho/src/lib.rs`, `sim-patho/src/strain.rs`, `sim-world/src/lib.rs`, `verification/src/main.rs`, `world-server/src/history.rs`) + 2 new files (`scripts/bench_ac_r2b.py`, `verification/src/bench_r2b.rs`). Zero edits to frozen files, `artifacts/static_audit.json`, or sealed seeds `20261226..=20261230`.

---

## 4. Required Output Format

Begin with:
- **VERDICT:** `APPROVE_WAVE2B2_COMMIT` or `REJECT`
State concisely whether the 3 post-R6 fixes, refreshed `12fbab21...` evidence hashes, and exact 17-file commit scope pass independent inspection with zero remaining commit-blocking defects.
