# REJECT-BY-DEFAULT ROUND 9 DELTA VERIFICATION REVIEW (`gpt-6.2-sol`, `xhigh`)

In `scratch/wave2b2_review/sol62_r7.md` and `sol62_r8.md`, you already PASSED **Sol R6 #1**, **Sol R6 #2**, **`stat()`/`read_bytes()` TOCTOU handling + `CASE_AI_OK`**, all **16 `12fbab21...` SHA-256 values**, inherited ACLs, **551 passed / 0 failed / 3 ignored** tests, static/disasm/cap-63 checks, Seed-24 provenance, AC control (`402.44 TPS`), and the exact 17-file commit scope — flagging solely ONE final TOCTOU gap at `scripts/bench_ac_r2b.py:651` (`bench_ac.save_unique_contended(payload_path, ...)`).

Zero Rust files changed (`target/release/verification.exe` remains `12fbab21cacd9e5c578cfe075e9c022d304010268fb1dff6715257ea6c679958`). ONLY `scripts/bench_ac_r2b.py` and `scratch/wave2b2_fix/test_r2b_wrapper.py` were updated, followed by live `static_audit`, live `bench_ac_r2b.py`, and the 41-group wrapper suite (`A`–`AJ`).

**DEFAULT POSTURE REMAINS REJECT.** Independently verify ONLY this contended-save TOCTOU fix, `CASE_AJ_OK`, and the updated SHA-256s below before issuing the commit verdict. *(Do NOT re-run Seed-24 40k pilot or rebuild Rust; `12fbab21...` and Seed-24 provenance are unchanged.)*

---

## 1. Exact Sol R8 Contended-Save TOCTOU Fix & Regression

1. **`scripts/bench_ac_r2b.py` (`4b81f5a70a5d78169c8f5d0e563dfcf3f566a35bc6790bd3f67d4bf15cd584a4`):**
   - Added `_save_unique_contended_bytes(payload_raw: bytes, out_path: Path, attempt: int) -> Path` (`itertools.count()` + exclusive `"xb"` open writing validated `payload_raw` directly into `out_path.parent`, unlinking any partial file on write error) and replaced `bench_ac.save_unique_contended(payload_path, out_path, attempt)` with `_save_unique_contended_bytes(payload_raw, out_path, attempt)`.
   - Zero post-read accesses to `payload_path` remain anywhere in `scripts/bench_ac_r2b.py`.

2. **`scratch/wave2b2_fix/test_r2b_wrapper.py` (`CASE_AJ_OK`):**
   - Triggers `POST_CONTENDED` (`def: 50.0`) while wrapping `Path.read_bytes` to unlink `payload_path` immediately after reading `payload_raw`, verifying `bench_ac_r2b.main()` returns `4`, writes the `EXHAUSTED_RETRIES_CONTENDED` sidecar (`outcome == "POST_CONTENDED"`), saves `contended_path` with matching SHA-256, and leaves `out_path` absent.

---

## 2. Updated Verification Evidence SHA-256s (Unchanged `12fbab21...` Binary)

- **`scripts/static_audit.py --with-self-test`:** `finding_count = 0`, `235/235`; `FROZEN_DIFF_LEN = 0` (including restored `artifacts/static_audit.json`).
- **`scratch/wave2b2_fix/test_r2b_wrapper.log` (`46cdfae9c80921e046ddc0baaf97438e90ca4edb3ffd72af585a52d3260b3576`):** `WRAPPER_TEST_RC=0`, `41` `CASE_*_OK` groups (`A`–`AJ`).
- **Live Clean AC `saturation-bench-r2b` (`scripts/bench_ac_r2b.py` post-fix):**
  - `scratch/wave2b2_fix/performance_r2b.json`: `7b4ebe0f4e1bf30834ada5988fb0b701d25334724db1dbdf8b8eb8b1a03a9285` (`RC=5` `BENCH_GATE_FAILED` prior to Perf Close, `289.0810 TPS`, `xpbd_core_ms=12.6508 ms`, `work_closure_ok=true`, `diag_hash_matches_timed=true`, `size_of_organism_bytes=1448`, `work_audited_ticks=215405 >= min_simd_lanes=215112`, `audited_leg_oct_budget_fallbacks=2551 <= 42109`, readable inherited ACLs without `/reset`).
  - `scratch/wave2b2_fix/performance_r2b.json.telemetry.json`: `bab90c488bae298d7ecd64c4e3c2d8fc0de95c4de1315a7e62c305a9805235fd`.
- **Unchanged `12fbab21...` Core Evidence & Exact 17-File Commit Scope:** Same as R7/R8 (`artifacts/performance.json` `4dc40689...`, `provenance.json` `4bbd214d...`, 15 tracked modifications + `scripts/bench_ac_r2b.py` + `verification/src/bench_r2b.rs`, zero frozen-file diffs).

---

## 3. Required Output Format

Begin with:
- **VERDICT:** `APPROVE_WAVE2B2_COMMIT` or `REJECT`
State concisely whether `_save_unique_contended_bytes`, `CASE_AJ_OK`, the updated SHA-256s, and the 17-file commit scope pass independent inspection with zero blocking defects.
