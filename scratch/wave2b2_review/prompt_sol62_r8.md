# REJECT-BY-DEFAULT ROUND 8 DELTA VERIFICATION REVIEW (`gpt-6.2-sol`, `xhigh`)

In `scratch/wave2b2_review/sol62_r7.md`, you already PASSED **Sol R6 #1**, **Sol R6 #2**, **all 16 refreshed SHA-256 values** (bound to `target/release/verification.exe` `12fbab21cacd9e5c578cfe075e9c022d304010268fb1dff6715257ea6c679958`), inherited ACLs, **551 passed / 0 failed / 3 ignored** tests, static/disasm/cap-63 checks, Seed-24 provenance, AC control (`402.44 TPS`), and the exact 17-file commit scope — rejecting solely on ONE TOCTOU gap in **Sol R6 #3** (`scripts/bench_ac_r2b.py:521-522`: `is_file()` followed by unguarded `stat()`).

Zero Rust files were modified since R7 (`target/release/verification.exe` remains `12fbab21...`). ONLY `scripts/bench_ac_r2b.py` and `scratch/wave2b2_fix/test_r2b_wrapper.py` were updated, followed by live `static_audit`, live `bench_ac_r2b.py`, and the 40-group wrapper test suite.

**DEFAULT POSTURE REMAINS REJECT.** Independently verify ONLY this Python TOCTOU delta and the updated SHA-256s below before giving the commit verdict. *(Do NOT re-run the Seed-24 40k pilot or rebuild Rust; `12fbab21...` and Seed-24 provenance are unchanged.)*

---

## 1. Exact Sol R7 #3 TOCTOU Fix & Fault-Injection Regression

1. **`scripts/bench_ac_r2b.py` (`c13b3ed68b98d1fd33fa63a20392fbc06ebe17ba85b1dff72b71956a7a55756a`):**
   - Replaced `is_file()` + `stat().st_size` with a single `try: st = payload_path.stat() except OSError:` block checking `stat.S_ISREG(st.st_mode)` (`payload_bytes = str(st.st_size)` if regular else `"not_regular"`, `"missing"` on `OSError`) BEFORE `if child_rc != 0:` / `BATTERY_TRANSITION_DURING_RUN` / `if not payload_exists:`.
   - Eliminated secondary reads in `summarize_r2b_json(payload_path, raw_bytes=payload_raw)`: `main()` reads `payload_raw = payload_path.read_bytes()` once inside the `(OSError, json.JSONDecodeError, ...)` handler, parses with `parse_constant=bench_ac._reject_json_constant`, hashes `raw_bytes` directly with `hashlib.sha256(data).hexdigest()`, and promotes `tmp_promote.write_bytes(payload_raw)` without touching `payload_path` again.

2. **`scratch/wave2b2_fix/test_r2b_wrapper.py` (`CASE_AI_OK`, lines 513-558):**
   - Fault-injects `FileNotFoundError` on `Path.stat` (`self.name == "performance.json"`) for both `child_rc=7` (`-> rc=7`, `CHILD_FAILED` sidecar saved, `out_path` absent) and `child_rc=0` (`-> rc=1`, `INVALID_JSON` sidecar saved, `out_path` absent), plus `FileNotFoundError` on `Path.read_bytes` (`child_rc=0 -> rc=1`, `INVALID_JSON` sidecar saved, `out_path` absent).

---

## 2. Updated Verification Evidence SHA-256s (Unchanged `12fbab21...` Binary)

- **`scripts/static_audit.py --with-self-test`:** `finding_count = 0`, `235/235`; `FROZEN_DIFF_LEN = 0` (including restored `artifacts/static_audit.json`).
- **`scratch/wave2b2_fix/test_r2b_wrapper.log` (`9b424626421d50136aa612b76ecafbc01ba59cf37d529460029341a05bd917a9`):** `WRAPPER_TEST_RC=0`, `40` `CASE_*_OK` groups (`A`–`AI`).
- **Live Clean AC `saturation-bench-r2b` (`scripts/bench_ac_r2b.py` post-fix):**
  - `scratch/wave2b2_fix/performance_r2b.json`: `034186a57fa7f8657f876f0da5b53f8ef88946cece303f7fa85802daefd9a2cc` (`RC=5` `BENCH_GATE_FAILED` prior to Perf Close, `308.4103 TPS`, `xpbd_core_ms=12.6589 ms`, `work_closure_ok=true`, `diag_hash_matches_timed=true`, `work_audited_ticks=215405 >= min_simd_lanes=215112`, `audited_leg_oct_budget_fallbacks=2551 <= 42109`, readable inherited ACLs without `/reset`).
  - `scratch/wave2b2_fix/performance_r2b.json.telemetry.json`: `50958b76c9f19eb48975e45129cd91d48a1525d9b15b6fa0a51ef8938b9386aa`.
- **All unchanged `12fbab21...` artifacts (already verified in R7):**
  - `target/release/verification.exe`: `12fbab21cacd9e5c578cfe075e9c022d304010268fb1dff6715257ea6c679958`
  - `scratch/wave2b2_fix/exe_sha256.txt`: `e1414d96c03f59b9524d36506d67c58c12b92640667ce5a4c72d8d6409bebfe0`
  - `scratch/wave2b2_fix/cargo_build_release.log`: `f39c148ebff4a8953f7ce8a1913b3ae0d260d0f5da53ba67495d2e8fabfebc01`
  - `scratch/wave2b2_fix/cargo_test_release.log`: `8581ab3411596d7e72275ee7fb8b7111d8e5c9c1504bf57a233d47020c8765e7`
  - `scratch/wave2b2_fix/disasm_unwind.log`: `b6db2c13b876d5e0a37c141c1f15cc9b353d0e2fb5f7f9165a219a74c35aaa15`
  - `scratch/wave2b2_fix/step0_check.json`: `af739b2c8c5e4615daa9a96de842395a19d0ca182583e8528a6e0b5b70ecb145`
  - `artifacts/performance.json`: `4dc4068946970c4cded45d25ff3a04d5c5e1dc216914c0227e26cffe0a853851`
  - `scratch/wave2b2_fix/perf_refresh_telemetry.json`: `76f745a197698941cb2c661abbebde231844c6b9b74dfc5f82a5f655c12a788f`
  - `scratch/wave2b2_fix/arm_16384_2048/provenance.json`: `4bbd214dd782325ddb2bebb7880f7ce3d74d6ee3961a4cbbe45a1616c176aae7`
- **Exact 17-File Commit Scope:** 15 modified tracked files (`Cargo.lock`, `artifacts/performance.json`, `sim-life/src/land.rs`, `sim-life/src/lib.rs`, `sim-life/src/mechanics.rs`, `sim-life/src/mechanics/legged_oct_avx2.rs`, `sim-life/src/mechanics/proto3_simd.rs`, `sim-life/src/organism_wire.rs`, `sim-patho/Cargo.toml`, `sim-patho/src/host.rs`, `sim-patho/src/lib.rs`, `sim-patho/src/strain.rs`, `sim-world/src/lib.rs`, `verification/src/main.rs`, `world-server/src/history.rs`) + 2 new files (`scripts/bench_ac_r2b.py`, `verification/src/bench_r2b.rs`).

---

## 3. Required Output Format

Begin with:
- **VERDICT:** `APPROVE_WAVE2B2_COMMIT` or `REJECT`
State concisely whether `scripts/bench_ac_r2b.py` TOCTOU handling, `CASE_AI_OK`, the updated SHA-256s, and the 17-file commit scope pass independent inspection with zero blocking defects.
