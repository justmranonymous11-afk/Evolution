# REJECT-BY-DEFAULT ROUND 10 DELTA VERIFICATION REVIEW (`gpt-6.2-sol`, `xhigh`)

In `scratch/wave2b2_review/sol62_r7.md` through `sol62_r9.md`, you already PASSED **Sol R6 #1**, **Sol R6 #2**, **`stat()`/`read_bytes()`/post-read TOCTOU handling (`CASE_AI_OK`, `CASE_AJ_OK`)**, all **16 `12fbab21...` SHA-256 values**, inherited ACLs, **551 passed / 0 failed / 3 ignored** tests, static/disasm/cap-63 checks, Seed-24 provenance, AC control (`402.44 TPS`), and the exact 17-file commit scope — flagging solely ONE final cleanup defect inside `_save_unique_contended_bytes` (`open("xb")` failure unlinking a destination file it never created).

Zero Rust files changed (`target/release/verification.exe` remains `12fbab21cacd9e5c578cfe075e9c022d304010268fb1dff6715257ea6c679958`). ONLY `scripts/bench_ac_r2b.py` and `scratch/wave2b2_fix/test_r2b_wrapper.py` were updated, followed by `static_audit`, live `bench_ac_r2b.py`, and the 42-group wrapper suite (`A`–`AK`).

**DEFAULT POSTURE REMAINS REJECT.** Independently verify ONLY this exclusive-create cleanup scope fix, `CASE_AK_OK`, and the updated SHA-256s below before issuing the commit verdict. *(Do NOT re-run Seed-24 40k pilot or rebuild Rust; `12fbab21...` and Seed-24 provenance are unchanged.)*

---

## 1. Exact Sol R9 Exclusive-Create Cleanup Fix & Regression

1. **`scripts/bench_ac_r2b.py` (`e79eb89519ea78468da1a6b77fe78c8230ecdbc48c216c28742e67a86f566070`):**
   - In `_save_unique_contended_bytes(payload_raw, out_path, attempt)` (`lines 324-345`): `try: fh = contended_path.open("xb") except FileExistsError: continue` now runs BEFORE the `written = False` / `finally: if not written: contended_path.unlink(missing_ok=True)` block. Any `PermissionError` or other `OSError` on `open("xb")` propagates immediately WITHOUT deleting an existing destination file; any failure after `open("xb")` succeeds unlinks the newly created partial file cleanly.
   - Applied the identical exclusive-create pattern to new `_promote_bytes_inherited_acl(payload_raw, out_path)` (`lines 347-368`), used at clean promotion (`main()`), guaranteeing neither contended nor promotion paths can unlink a file they did not create.

2. **`scratch/wave2b2_fix/test_r2b_wrapper.py` (`CASE_AK_OK`):**
   - Injects `PermissionError` on `Path.open("xb")` for pre-existing `_contended_1_<pid>_0.json` and `.promote.<pid>.0.tmp`, verifying both exceptions propagate and BOTH pre-existing files remain untouched (`b"KEEP_ME"`, `b"KEEP_PROMOTE"`).
   - Injects `OSError` inside `fh.write(...)` after `Path.open("xb")` succeeds, verifying the exception propagates AND the newly created partial file is unlinked cleanly.

---

## 2. Updated Verification Evidence SHA-256s (Unchanged `12fbab21...` Binary)

- **`scripts/static_audit.py --with-self-test`:** `finding_count = 0`, `235/235`; `FROZEN_DIFF_LEN = 0` (including restored `artifacts/static_audit.json`).
- **`scratch/wave2b2_fix/test_r2b_wrapper.log` (`be1243e2897156930acd2bf9cff966663c420630205239f828c3f6bbf87bb9b0`):** `WRAPPER_TEST_RC=0`, `42` `CASE_*_OK` groups (`A`–`AK`).
- **Live Clean AC `saturation-bench-r2b` (`scripts/bench_ac_r2b.py` post-fix):**
  - `scratch/wave2b2_fix/performance_r2b.json`: `4ffeb1a5d7aea597e1f38c32575679afdccae14f2a7d54b0f34a407f5cc8b301` (`RC=5` `BENCH_GATE_FAILED` prior to Perf Close, `306.8926 TPS`, `xpbd_core_ms=12.5959 ms`, `work_closure_ok=true`, `diag_hash_matches_timed=true`, `size_of_organism_bytes=1448`, `work_audited_ticks=215405 >= min_simd_lanes=215112`, `audited_leg_oct_budget_fallbacks=2551 <= 42109`, readable inherited ACLs without `/reset`).
  - `scratch/wave2b2_fix/performance_r2b.json.telemetry.json`: `7d54a6e56125264ebf0cba3d7b0fecd832d2adcbf33304c9650d0ae2cf871389`.
- **Unchanged `12fbab21...` Core Evidence & Exact 17-File Commit Scope:** Same as R7–R9 (`artifacts/performance.json` `4dc40689...`, `provenance.json` `4bbd214d...`, 15 tracked modifications + `scripts/bench_ac_r2b.py` + `verification/src/bench_r2b.rs`, zero frozen-file diffs).

---

## 3. Required Output Format

Begin with:
- **VERDICT:** `APPROVE_WAVE2B2_COMMIT` or `REJECT`
State concisely whether `_save_unique_contended_bytes` / `_promote_bytes_inherited_acl`, `CASE_AK_OK`, the updated SHA-256s, and the 17-file commit scope pass independent inspection with zero blocking defects.
