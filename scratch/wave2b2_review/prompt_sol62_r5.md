# REJECT-BY-DEFAULT ROUND 5 DELTA VERIFICATION REVIEW (`gpt-6.2-sol`, `xhigh`)

You previously reviewed Wave 2B2 in `C:\Users\George\.gemini\antigravity\scratch\evolution\Evolution` (`scratch/wave2b2_review/sol62_r4.md`) and returned `REJECT` for 3 remaining validator/exception-handling gaps in `scripts/bench_ac_r2b.py`. All other R3/R4 items (all 17 commit paths, 0 frozen diffs, `544/544` release tests, `static_audit` 0 findings / 235/235, `verification.exe` SHA-256 `0A25E0FD7E9AE6CBB74484183E93A83A30377FBACEC6760CE59023B73775A197`, `step0-check`, `artifacts/performance.json` `404.51 TPS / 10.0169 ms`, full-flag Seed-24 40k pilot + v15 `inspect-world`) remain unchanged.

---

## 1. Exact Fixes Implemented (`scripts/bench_ac_r2b.py`)

1. **R4 Blocker 1 — Unconditional funded work audit (`scripts/bench_ac_r2b.py`):**
   - Required `_req_bool(raw_obj, "r2b_enabled_mode", "payload") is True`.
   - Required `effective_flags` is `dict`, EVERY one of the 18 production boolean flags (`_EXPECTED_R2B_BOOL_FLAGS`, including `use_funded_target_slew`) is literal `True`, and `effective_flags.p2_spatial_eps == 0.15` (`abs(...) <= 1e-12`).
   - Required `r2b_work_diagnostics.work_audit_active is True` unconditionally (both in `summarize_r2b_json` and in `work_ok`), `work_audited_ticks > 0` in `work_upper_ok`, and `timed_audited_quad_hits > 0 and timed_audited_leg_oct_hits > 0` unconditionally in `exp_xpbd_r2b`.

2. **R4 Blocker 2 — Complete `r2b_work_diagnostics` schema & monotonic invariants (`scripts/bench_ac_r2b.py`):**
   - Validated ALL 23 fields emitted by `verification/src/bench_r2b.rs:739-767`: strict bools (`work_closure_ok`, `diag_hash_matches_timed`, `work_audit_active`), strict non-negative ints (`work_closure_violations`, `work_unaudited_ticks`, `work_nonfinite_ticks`, `work_zero_budget_ticks`, `work_audited_ticks`, `work_funded_audited_ticks`, `work_peel_only_ticks`, all `timed_audited_*` & `audited_*` quad/leg_oct hit/fallback counters, `size_of_organism_bytes > 0`), and finite non-negative floats (`work_max_excess_j >= 0.0`, `work_pos_j_sum >= 0.0`, `work_debited_j_sum >= 0.0`).
   - Enforced cross-counter invariants:
     - `work_funded_audited_ticks + work_peel_only_ticks <= work_audited_ticks`
     - `work_zero_budget_ticks <= work_audited_ticks` and `work_nonfinite_ticks <= work_audited_ticks`
     - All 6 whole-run `audited_*` SIMD hit/fallback counters `>=` their `timed_audited_*` counterparts.

3. **R4 Blocker 3 — `OverflowError` routed through `INVALID_JSON` (`scripts/bench_ac_r2b.py`):**
   - Wrapped `float(val)` inside `_req_finite_float` (`try ... except OverflowError as exc: raise ValueError(...) from exc`).
   - Added `OverflowError` to `main()`'s `INVALID_JSON` exception tuple (`(json.JSONDecodeError, UnicodeDecodeError, ValueError, KeyError, TypeError, OverflowError)`).

---

## 2. Fresh Verification After Update

- **Expanded 10-Case Fault-Injection Test Suite (`scratch/wave2b2_fix/test_r2b_wrapper.py`, `scratch/wave2b2_fix/test_r2b_wrapper.log`):**
  - Cases A–D: Case A (timing pass + `work_closure_violations=1` -> `rc=5`, `BENCH_GATE_FAILED`, payload & sidecar saved with matching SHA-256); Case B (`work_closure_ok=True` with `violations=1` -> `rc=1`, `INVALID_JSON`); Case C (`passed=True` with `work_closure_ok=False` -> `rc=1`, `INVALID_JSON`); Case D (clean pass -> `rc=0`, `CLEAN_OK`).
  - Cases E–J (direct R4 repros): Case E (`work_audit_active=False` + `use_funded_target_slew=False` -> `rc=1`, `INVALID_JSON`); Case F (`work_audit_active=False` + `use_funded_target_slew=None` -> `rc=1`, `INVALID_JSON`); Case G (missing `work_pos_j_sum` -> `rc=1`, `INVALID_JSON`); Case H (`work_debited_j_sum=True` -> `rc=1`, `INVALID_JSON`); Case I (`work_funded_audited_ticks > work_audited_ticks` -> `rc=1`, `INVALID_JSON`); Case J (`work_max_excess_j = 10**400` -> `rc=1`, `INVALID_JSON` sidecar saved, payload not promoted).
- **Fresh Live Clean AC `saturation-bench-r2b` (`scratch/wave2b2_fix/performance_r2b.json` + `.telemetry.json`):**
  - Clean AC Attempt 3 (`BgCPU=3.46%`, `InRunPerf mean=140.55%`, `InRunDef max=7.53%`, all 8 `checks=true`, `rc=5`): `tps=302.82`, `xpbd_core_ms=12.4892 ms`, `measured_total_core_ms=16.8693 ms`, `wall_derived_total_core_ms=16.9135 ms`, `work_closure_ok=true`, `diag_hash_matches_timed=true`, `work_closure_violations=0`, `exe_sha256` & `payload_sha256` exact match.
- **`scripts/static_audit.py --with-self-test`:** `finding_count: 0`, `235/235`; `git diff 7c0d4f9` on all 6 frozen files = `0`.

---

## 3. Required Output Format

Begin with:
- **VERDICT:** `APPROVE_WAVE2B2_COMMIT` or `REJECT`
List:
- **Blocking Defects (if any):** confirm whether all 3 R4 items are fixed cleanly with zero remaining defects.
- **Non-Blocking Notes / Commit Readiness:** confirm 17-file commit readiness and R2B Perf Close next step.
