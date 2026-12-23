# REJECT-BY-DEFAULT ROUND 4 DELTA VERIFICATION REVIEW (`gpt-6.2-sol`, `xhigh`)

You previously reviewed Wave 2B2 in `C:\Users\George\.gemini\antigravity\scratch\evolution\Evolution` (`scratch/wave2b2_review/sol62_r3.md`) and returned `REJECT` solely for **1 blocking defect** in `scripts/bench_ac_r2b.py:241`:
> *"The R2B benchmark wrapper discards the evidence for a work-closure failure when performance passes."*

No Rust files, Cargo manifests/lockfiles, or `artifacts/performance.json` were modified after R3; `target/release/verification.exe` remains bit-identical (`SHA-256 = 0A25E0FD7E9AE6CBB74484183E93A83A30377FBACEC6760CE59023B73775A197`).

---

## 1. Exact Fix Implemented (`scripts/bench_ac_r2b.py`)

Added strict dedicated validator `summarize_r2b_json(payload_path: Path)` (with `_req_bool`, `_req_nonneg_int`, `_req_finite_float` rejecting bools in numeric fields) and updated `main()`:
- Parses `raw_obj` directly, checks strict types/finiteness on `passed`, `cpu_budget_pass`, `measured_8thread_tps_pass`, `xpbd_core_ms` (`> 0` and matching `phases[xpbd]` within `1e-9`), `xpbd_r2b_pass`, and all `r2b_work_diagnostics` fields.
- Recomputes `work_upper_ok` (`diag_hash_matches_timed`, `violations == 0`, `unaudited == 0`, `nonfinite == 0`, `zero_budget == 0`, `max_excess_j <= 0.0`, `work_audited_ticks > 0` when `use_funded_target_slew`), rejecting tampered `work_closure_ok=True` or `work_audit_active=False` with `ValueError`.
- Evaluates frozen `bench_ac.summarize_json(..., "saturation-bench")` on a transient sibling `_ctrl_check_*.json` (`passed` set to `raw_cpu_pass and raw_tps_pass`, unlinked in `finally:`) so EVERY frozen control timing/phase/overrun/audit check still runs cleanly.
- Verifies `raw_passed is (ctrl_passed and work_closure_ok)` AND verifies `xpbd_r2b_pass` matches the full `verification/src/bench_r2b.rs:616-623` formula (`ctrl_passed and meas_8t >= 400.0 and xpbd_core_ms <= 10.12 and meas_tot <= 20.0 and work_closure_ok and (hits > 0 if funded)`).
- Restores `summary["passed"] = raw_passed`, recomputes `summary["payload_sha256"] = bench_ac.sha256_file(payload_path)`, wraps `summarize_r2b_json` in `try ... except (...)` writing `INVALID_JSON` telemetry (`exit_code = 1`) on corrupt payloads, and tightens `work_ok` + sets `attempt_rec["outcome"] = verdict` cleanly before writing payload + sidecar on `CLEAN_OK` (`rc=0`) or `BENCH_GATE_FAILED` (`rc=5`).

---

## 2. Fresh Verification Tied to Updated `scripts/bench_ac_r2b.py`

- **4-Case Fault-Injection End-to-End Test (`scratch/wave2b2_fix/test_r2b_wrapper.py`, `scratch/wave2b2_fix/test_r2b_wrapper.log`):**
  - **Case A (Sol R3 repro: passing timing `404.51 TPS / 10.0169 ms` + `work_closure_violations=1`, `work_closure_ok=False`, `passed=False`, `xpbd_r2b_pass=False`):** exits **`5`**, saves `performance_r2b.json`, writes `.telemetry.json` with `final_verdict == "BENCH_GATE_FAILED"`, `exit_code == 5`, matching `payload_sha256`, `summary["passed"] is False`.
  - **Case B (tampered `work_closure_ok=True` with `violations=1`):** exits **`1`**, `final_verdict == "INVALID_JSON"`, does NOT promote payload.
  - **Case C (tampered `passed=True` with `work_closure_ok=False`):** exits **`1`**, `final_verdict == "INVALID_JSON"`, does NOT promote payload.
  - **Case D (clean pass: passing timing + `work_closure_ok=True`, `passed=True`, `xpbd_r2b_pass=True`):** exits **`0`**, saves payload + sidecar (`final_verdict == "CLEAN_OK"`, matching `payload_sha256`).
- **Fresh Live Clean AC `saturation-bench-r2b` (`scratch/wave2b2_fix/performance_r2b.json` + `.telemetry.json`):**
  - Clean AC Attempt 5 (`BgCPU=1.45%`, `InRunPerf mean=141.60%`, `InRunDef max=7.48%`, all 8 `checks=true`): `rc=5` (`BENCH_GATE_FAILED`), `tps=294.32`, `xpbd_core_ms=12.5422 ms`, `measured_total_core_ms=16.9697 ms`, `wall_derived_total_core_ms=17.0181 ms`, `work_closure_ok=true`, `diag_hash_matches_timed=true`, `work_closure_violations=0`, `exe_sha256` matches `0A25E0FD...`, `payload_sha256` matches file SHA-256.
- **Unchanged Verified Substrate:** Exact 17-file diff, `0` frozen-file diff vs `7c0d4f9`, `scripts/static_audit.py` -> `0` findings (`235/235`), `544/544` release tests passed, CLI negative checks (`rc=1`, `0` `.gnsz`), `disasm_unwind.log` (`0` FMA, `48,680 B` max frame, `4` oct monos), `step0_check.json`, `artifacts/performance.json` (`404.51 TPS / 10.0169 ms`), full-flag Seed-24 `16384/2048` 40k pilot + `inspect-world` v15.

---

## 3. Required Output Format

Begin with:
- **VERDICT:** `APPROVE_WAVE2B2_COMMIT` or `REJECT`
List:
- **Blocking Defects (if any):** verify whether R3 Blocker 1 (`scripts/bench_ac_r2b.py`) is fully fixed and check that no new defect exists.
- **Non-Blocking Notes / Commit Readiness:** confirm 17-file commit readiness and R2B Perf Close next step.
