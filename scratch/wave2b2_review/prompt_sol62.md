# REJECT-BY-DEFAULT POST-IMPLEMENTATION SYSTEMS, SIMD & SERIALIZATION REVIEW (`gpt-6.2-sol`, `xhigh`)

You are reviewing Wave 2B2 in `C:\Users\George\.gemini\antigravity\scratch\evolution\Evolution` prior to git commit.
**DEFAULT POSTURE: REJECT.** Actively hunt for ANY correctness, determinism, memory-safety, SIMD/scalar-parity, serialization, work-closure, or frozen-file violation. Do not trust metrics blindly — inspect `git diff HEAD -- <file>`, the untracked Wave 2B2 files, and the repository source directly!

---

## 1. Exact Scope to Audit (Wave 2B2 vs `HEAD` `321e134` / Frozen Baseline `7c0d4f9`)

Modified tracked files vs `HEAD` (`321e134`):
- `sim-life/src/mechanics.rs`
- `sim-life/src/mechanics/proto3_simd.rs`
- `sim-life/src/mechanics/legged_oct_avx2.rs`
- `sim-life/src/lib.rs`
- `sim-life/src/land.rs`
- `sim-life/src/organism_wire.rs`
- `sim-patho/Cargo.toml` (+ `Cargo.lock` `-1` line removing unused `tracing` from `sim-patho`)
- `sim-patho/src/host.rs`, `sim-patho/src/lib.rs`, `sim-patho/src/strain.rs`
- `sim-world/src/lib.rs`
- `world-server/src/history.rs`
- `verification/src/main.rs`
- `artifacts/performance.json`

New untracked source files created for Wave 2B2:
- `verification/src/bench_r2b.rs`
- `scripts/bench_ac_r2b.py`

**Frozen files (MUST be 0 diff vs `7c0d4f9`):**
`verification/gates.toml`, `sim-world/src/flux.rs`, `verification/src/bench.rs`, `scripts/static_audit.py`, `scripts/bench_ac.py`, `sim-life/src/mechanics/quad_avx2.rs`.

**Sealed seeds (MUST NOT be referenced/tuned on yet):** `20261226..=20261230`.

---

## 2. Reported Pre-Review Verification Evidence (Verify Against Code!)

- `git diff --exit-code 7c0d4f9` across all 6 frozen files: `0` diff.
- `scripts/static_audit.py`: `{"ok": true, "finding_count": 0}`; math ban regex `\.(mul_add|sqrt|sin|cos)\(` across `mechanics.rs`, `proto3_simd.rs`, `legged_oct_avx2.rs`: `0` hits.
- `cargo build --release --workspace`: `RC=0`, `0` warning lines.
- `cargo test --release --workspace -- --test-threads=1`: `0` failures (`383` in `sim-life`, plus all other crates).
- `verification step0-check`: `sat_zero_drift=true`, `sat_cand_zero_drift=true`, `ckpt_zero_drift=true`, 1T==8T Blake3 parity (`a221097e...` & `a887fbfa...`), exact legacy v9 hashes.
- `artifacts/performance.json` (`CLEAN_OK`, `BgCPU=1.25%`, `InRunDef(n=29, max=0.00%)`): `measured_8thread_saturated_tps=410.34`, `xpbd=9.971 ms`, `passed=true`.
- Earlier `dumpbin` (prior to final warning `#[allow(dead_code)]` cleanup): `TOTAL_FMA: 0`, `MAX_MECH_FRAME_BYTES: 48632`, `AUDITED_OCT_MONOS: 4`. (Please also check whether the current `mechanics.rs` / `proto3_simd.rs` / `legged_oct_avx2.rs` code could generate FMA or exceed 64 KB stack frames.)
- **R2B Benchmark Gap (`scratch/wave2b2_ac_opt/profile_r2b.json` & probe):**
  - `cand`: `w1=16.189 ms, tps8=400.95, p1=10.235, p2=1.469, non=4.485`
  - `full_r2b`: `w1=17.508 ms, tps8=317.09, p1=10.546, p2=1.668, non=5.294` (`p1_leg_octs=224.5, p1_scalar_leg=0.0, hits=(23857, 18360)`)
  - Un-instrumented R2B probe breakdown: `xpbd=11.8497 ms` vs `cand` `9.9304 ms` (`+1.92 ms`), `l2_dev_weather=0.7912 ms` vs `0.2506 ms` (`+0.54 ms`: `l2_somatic_dev=0.6598 ms`, `l2_modal_dev=0.1311 ms`), `l1_flux=0.8259 ms` vs `0.425 ms` (`+0.40 ms`), `bookkeeping=0.4850 ms` vs `0.405 ms`.
- **Seed-24 (`20261224`) 40k `pilot-taxis` 3-arm results (`scratch/wave2b2_viral/summary_3arm_compact.json`):**
  - Across all 3 arms (`4096/2048`, `16384/2048`, `16384/8192`): `zero_drift=true`, `work_closure_violations=0`, `work_unaudited_ticks=0`, `work_nonfinite_ticks=0`, `work_max_excess_j=0.0`, `work_audited_ticks=4,506,369..4,545,012`, `audited_quad_hits=915,779..971,281`, `audited_quad_budget_fallbacks=0`.

---

## 3. Required Audit Tasks (Reject Unless Zero Blocking Defects)

1. **SIMD / Scalar Bit-Exactness, Work-Closure & Stack Safety (`mechanics.rs`, `proto3_simd.rs`, `legged_oct_avx2.rs`):**
   - Audit `Proto3AuditBuf` shrinking, direct setup computation in `pack_batch_setup`, `audit_substep0_act_work`, final-substep force capture moved out of the substep loop with SIMD `|lam| < 1e140` guard, Opt E1 budget threading into pelagic pair/quad SIMD vs scalar fallback, and Opt E2 (`projected_plane_hinge_phi` / `eval_hd_hinge_c1_c2_only`). Could ANY edge case diverge from scalar, miss an audit check, leak non-finite state, trigger FMA, or cause determinism drift across threads?
2. **Pass 1/Pass 2 Dispatch, Modal Admission & Optical Cache (`lib.rs`):**
   - Audit Opt E0 (`scratch_p5_work_ledgers/funded_flags/budgets`), Opt E1 pelagic budget plumbing, and Opt F (`projected_optical_area_units`, `canopy_bin_atten_from_taus_f2`, `compute_canopy_light_fields_with_proj_cache`) — check for stale scratch/borrow bugs, deterministic ordering, or subtle optical mismatch.
3. **GNSC v15 Wire & Persistence (`organism_wire.rs`, `world-server/src/history.rs`):**
   - Verify actuator energy/slew/pending states round-trip bit-exactly across snapshots, migrations (v13/v14 -> v15), and `World` determinism checks.
4. **O(1) Viral Arena (`sim-patho/src/{lib,strain,host}.rs`):**
   - Check memory bounds, `BTreeMap`/deterministic iteration (zero `HashMap`!), `PruneSession` safety, capacity accounting, and zero ledger leaks on refusal/pruning.
5. **R2B Harness & Bench Parity (`verification/src/bench_r2b.rs`, `scripts/bench_ac_r2b.py`):**
   - Verify `bench_r2b.rs` exercises authentic production R2B paths cleanly without shortcuts or interference with frozen `bench.rs`.
6. **Commit Hygiene Note (`Cargo.lock` vs 16 named files):**
   - Note that `sim-patho/Cargo.toml` dropped unused `tracing` and Cargo updated `Cargo.lock` (`-1` line). Confirm whether `Cargo.lock` MUST be committed alongside `sim-patho/Cargo.toml` (for `--locked` reproducibility).
7. **Surgical R2B Perf Optimization Plan (Post-Commit Pass):**
   - Inspect why `full_r2b` lags `cand` (`xpbd +1.92 ms`, `l2_dev_weather +0.54 ms`, `l1_flux +0.40 ms`, `p1_leg_octs=224.5` vs `p1` & `p2` & `non`). Give an exact, numbered, zero-drift optimization plan to bring `full_r2b` on 3+3 clean AC runs to `xpbd <= 10.12 ms` and `8T >= 400 TPS` while preserving 0-ULP scalar parity and zero thermodynamic drift.

---

## 4. Required Output Format

Start with an explicit section:
- **VERDICT:** `REJECT` or `APPROVE_WAVE2B2_COMMIT`
Then provide:
- **Blocking Defects (if any):** file, line range, mechanism, reproduction/proof.
- **Non-Blocking Findings / Hygiene (including `Cargo.lock`):** exact details.
- **Verified Strengths:** only what you directly observed in files.
- **Surgical R2B Performance Close Plan:** exact hotspot root causes & patch steps with expected ms savings.
