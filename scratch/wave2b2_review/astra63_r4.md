**VERDICT:** `REJECT`

**Wave 2B2 still has two commit-blocking defects.** The specific R3 numerical counterexamples have been repaired, but independent regression probes exposed a remaining B1 checkpoint-replay divergence and B3 acceptance of physically impossible work evidence.

The supplied Seed-24 conservation results remain valid. R2B performance and biological emergence are excluded from this rejection.

## 1. Independent remediation verdicts

| Review item | Verdict | Independent finding |
|---|---|---|
| B1 — Structural energy accounting | **FAIL** | Walker and consecutive-cut accounting pass. Cache invalidation still changes surviving hinge history and subsequent motion. |
| B2 — Live/assay equivalence | **PASS** | All five budgets and 24,000 independently reconstructed prepaid transitions agree exactly. |
| B3 — Verification integrity | **FAIL** | Zero-slack arithmetic is fixed. Impossible funding and audit-coverage combinations still receive `CLEAN_OK`. |
| Warm-up attribution | **PASS** | Both corrected timed SIMD counts reproduced exactly. |
| Release and conservation evidence | **PASS with provenance qualification** | All supplied hashes match. Fresh checkpoint inspection and independent conservation audit pass. |
| Proposed 17-file scope | **PASS** | Exactly 15 modified tracked files and two new source files. |

## 2. Remaining commit blockers

### B1 — Identical checkpoints produce different post-severance trajectories

**Confirmed dynamically through the production GNSC v15 serialization path and unmodified release libraries.**

The original structural-energy repairs work correctly.

| Regression | Independent result |
|---|---:|
| Walker discarded edge energy | 3.81832944e-8 J |
| Walker discarded leg energy | 5.05640681e-7 J |
| Recorded walker structural loss | 5.43823975e-7 J |
| Unaccounted walker energy | **0 J** |
| Double-cut initial energy | 5.67907670e-14 J |
| Double-cut surviving energy | 5.94641349e-15 J |
| Double-cut recorded loss | 5.08443535e-14 J |
| Unaccounted double-cut energy | **0 J** |

The serialized pending double-cut state matched the sequentially reconciled reference byte-for-byte.

However, [mechanics.rs:9523–9527](sim-life/src/mechanics.rs#L9523) clears the structural cache while retaining canonical actuator state.

When a severance follows that invalidation, [mechanics.rs:9596–9635](sim-life/src/mechanics.rs#L9596) cannot reconstruct the original hinge identities. It charges all remaining hinge energy to structural loss.

Restoring the identical serialized state rebuilds the cache at [mechanics.rs:13635](sim-life/src/mechanics.rs#L13635), allowing those hinges to survive the same severance.

I tested three copies of the eight-node swimmer fixture.

| Measurement | Warm cache | Invalidated cache | GNSC restored |
|---|---:|---:|---:|
| Surviving hinge forces | 5 | 0 | 5 |
| Retained hinge energy | 6.98076135e-15 J | 0 J | 6.98076135e-15 J |
| Structural loss | 4.98100057e-14 J | 5.67907670e-14 J | 4.98100057e-14 J |
| Subsequent passive actuator work | 0 J | 0 J | 0 J |

All three pre-cut checkpoint envelopes were **byte-identical**, with the same raw BLAKE3 digest.

```text
0348316172b1e2bd136dab71b206a40b632a94e927d1a066de53e55e3e42c07a
```

After one identical severance and one zero-budget mechanics step:

- Warm versus restored maximum coordinate difference was **0 m**.
- Invalidated versus restored maximum coordinate difference was **2.57420517 mm**.
- Maximum velocity difference was **0.0821890 m/s**.

I also exercised controlled cache invalidation and severance on copies of 753 eligible organisms from the actual Seed-24 checkpoint. **727 produced different serialized post-cut states**, with a maximum subsequent coordinate difference of 172.29 µm.

These are controlled counterexamples. I found no evidence that this sequence occurred during the recorded pilot.

[Production GNSC reproduction](target/astra_r4_independent/gnsc_cut.rs) · [Measured results](target/astra_r4_independent/gnsc_cut.log) · [Mechanical probe results](target/astra_r4_independent/probe.log)

A further malformed-wire probe confirmed that the restore path accepts simultaneous pending and active hinge histories. Reconciliation silently discarded an injected `1e-6 J` active entry.

**Required correction:** Preserve canonical hinge identities independently of transient cache availability, or reconstruct the pre-edit cache before remapping. Reject contradictory pending and active wire histories. Add regression coverage comparing warm, invalidated and restored pre-cut states through subsequent passive and funded steps.

### B3 — Physically impossible work evidence still receives certification

All **22 supplied wrapper cases passed independently**, including the previous 20 nJ and one-ULP counterexamples.

The Rust and Python aggregate inequalities now correctly enforce zero slack. Genuine excess evidence also retains RC 5.

Additional fault injections exposed two independent acceptance gaps.

#### Counterexample A — Escrow funding exceeds the physical maximum

I changed only two counters in the supplied passing timing fixture.

| Field | Injected value |
|---|---:|
| Fresh paid ticks | 0 |
| Escrow-only ticks | 42,109 |
| Funded audited ticks | 42,109 |
| Debited energy | 40.133895765793 J |
| Positive actuator work | 2.107745684774 J |
| Rust closure predicate | **true** |
| Python wrapper | **RC 0, CLEAN_OK** |

The prepaid escrow cap at [lib.rs:2492](sim-life/src/lib.rs#L2492) is strictly below 1 µJ per event.

Even granting every escrow-only event the maximum possible balance, 42,109 events could supply less than **0.042109 J**.

The accepted debit exceeds that upper bound by a factor of **953.10**. Positive actuator work alone exceeds it by approximately 50 times.

[Promoted contradictory payload](target/astra_r4_independent/test_r2b_r4_escrow_without_payments_noj0a0m9/performance_r2b.json) · [CLEAN_OK telemetry](target/astra_r4_independent/test_r2b_r4_escrow_without_payments_noj0a0m9/performance_r2b.json.telemetry.json)

#### Counterexample B — Fewer audited events than executed SIMD lanes

The recorded SIMD counters require at least:

```text
4 × 21,137 + 8 × 16,320 = 215,108 audited lanes
```

The production dispatch writes four ledgers per quad at [lib.rs:32446–32455](sim-life/src/lib.rs#L32446) and eight per oct at [lib.rs:32003–32012](sim-life/src/lib.rs#L32003).

Changing only `work_audited_ticks` from 215,405 to **215,107** produced:

| Gate | Result |
|---|---|
| Rust closure predicate | **true** |
| Python wrapper | **RC 0, CLEAN_OK** |
| Contradictory payload promoted | **Yes** |

[Promoted missing-lane payload](target/astra_r4_independent/test_r2b_r4_missing_lane_y_pj9ed1/performance_r2b.json)

There is also a Rust/Python disagreement over funded-event bounds. The Rust predicate accepts 42,109 funded audited ticks against 42,108 total audited ticks. Python rejects that payload.

Conversely, Python includes peel-only events in its audited-event upper bound at [bench_ac_r2b.py:163](scripts/bench_ac_r2b.py#L163). The independently instrumented strong-holdfast regression recorded one legitimate peel-only event with **zero audited mechanics events** and zero closure violations.

**Required correction:**

- Enforce compatible funding bounds in [bench_r2b.rs:1021–1056](verification/src/bench_r2b.rs#L1021) and [bench_ac_r2b.py:158–223](scripts/bench_ac_r2b.py#L158).
- Verify aggregate debit against available funding, including the escrow-only upper bound. Export fresh paid microjoules to strengthen independent reconciliation.
- Require funded audited events to fit within total audited events, treating peel-only events separately.
- Reconcile audited SIMD lane coverage against audited-event totals and enforce identical timed/diagnostic counters where required.
- Preserve genuine closure failures as RC 5 evidence.

[Standalone fault-injection reproduction](target/astra_r4_independent/repro_b3.py) · [Rust predicate harness](target/astra_r4_independent/b3_cases.rs) · [Comparative results](target/astra_r4_independent/b3_cases.json)

## 3. B2 — Independent scientific-equivalence verification

**PASS.**

The unified preparation path at [mechanics.rs:14911–14929](sim-life/src/mechanics.rs#L14911) resolves the original partial-budget divergence.

I independently exercised the live-style call with `audit_out=None`, unprepared mechanics and causal work-audit dispatch.

| Budget | Positive actuator work in all three paths |
|---:|---:|
| 0 J | 0 J |
| 1e-7 J | 2.1716904524624766e-8 J |
| 1e-6 J | 1.9298476088019030e-7 J |
| 2e-6 J | 3.5148985699052810e-7 J |
| 1 J | 5.4401726333431840e-6 J |

All corresponding work, position, velocity and serialized actuator-state comparisons passed.

The independent R3 prepaid fixture produced:

| Measurement | Result |
|---|---:|
| Transitions exercised | 24,000 |
| Previously divergent debit budgets | 4,590 |
| Remaining budget differences | **0** |
| Remaining work differences | **0** |
| Remaining serialized-state differences | **0** |
| Remaining position differences | **0** |

One implementation qualification applies. The ordinary live Phase 5 path at [lib.rs:33179–33184](sim-life/src/lib.rs#L33179) still performs equivalent inline arithmetic. The claim that every dispatch site directly calls the shared helper is overstated. The measured bitwise equivalence is nevertheless established.

[Independent optimized probe results](target/astra_r4_independent/probe.log)

## 4. Release verification and hygiene

The reviewed executable SHA-256 matches exactly.

```text
8fa72a6be30c0d7c800ae07b6e339c3d961fb5b2ee5e799ab8da2e84aca45bf5
```

I completed a fresh isolated `cargo test --workspace --release --locked --offline -- --test-threads=1` build and run.

| Check | Independently verified |
|---|---:|
| Workspace tests | **547 passed, 0 failed, 3 ignored** |
| Compiler warnings | 0 |
| Matching supplied test names and outcomes | Yes |
| GNSC v15 regressions | 7 passed |
| Wrapper regressions | 22 passed |
| Static audit | 0 findings, 235/235 self-tests |
| Frozen files against `7c0d4f9` | 6 unchanged |
| `artifacts/static_audit.json` | Unchanged |
| Sealed-seed references / simulation `.sqrt(` hits | 0 / 0 |
| Whole executable / mechanics FMA | 0 / 0 |
| Audited oct specializations | 4 |
| Named mechanics unwind functions | 621 |
| Maximum mechanics frame | 48,680 bytes |
| Frames ≥65,536 bytes | 0 |
| Invalid cap 63 | RC 1, zero checkpoints |

Fresh `step0-check` reproduced both 1-thread/8-thread hash pairs, all three zero-drift results, 124 preserved sexual spores and the pinned legacy hash.

```text
26e108ffa16122b10144380804b1c7ea67df1b3745075aeab6ae28ab6786eac4
```

The fresh disassembly report matched the supplied SHA-256 exactly.

```text
d43a760d3c25deadcbac55b208be649472e3ff0cc6e35f8109bb14a5cf7d9808
```

[Fresh workspace log](target/astra_r4_independent/workspace.log) · [Static audit](target/astra_r4_independent/static.log) · [Disassembly](target/astra_r4_independent/disasm.log) · [Replay results](target/astra_r4_independent/step0/step0_check.json)

## 5. Seed-24 conservation and thermodynamics

**PASS for the supplied 40,000-tick checkpoint and recorded pilot evidence.**

I independently reloaded the checkpoint using the specified release executable. The fresh inspection matched every field of the supplied inspection report.

I additionally linked a separate checkpoint reader against the freshly built workspace libraries, recalculated the conservation audit and repacked the world. The resulting compressed checkpoint was byte-identical.

| Invariant | Verified result |
|---|---:|
| Seed / tick | 20261224 / 40,000 |
| GNSC version / provenance notes | 15 / empty |
| Eight elemental deltas | All exactly zero |
| Living water / organic deltas | 0 / 0 µmol |
| Particle partition delta | 0 µmol |
| Orphan hosts / duplicate owners | 0 / 0 |
| `World::audit()` | Pass |
| Capacity / prune threshold | 16,384 / 2,048 |
| Resident / extant strains | 10,278 / 5,834 |
| Peak occupancy | 14,396 |
| Capacity refusals | 0 |
| Audited work events | 4,545,012 |
| Fresh paid + escrow-only | 158,579 + 4,346 |
| Funded audited / peel-only | 162,925 / 0 |
| Positive work | 0.011650798695 J |
| Debited energy | 0.330632554541 J |
| Closure violations / unaudited / nonfinite | 0 / 0 / 0 |
| Maximum excess | 0 J |

The causal preloaded assay reproduced 196,608 accepted substeps per arm, zero balance violations, zero unexplained positive energy and zero passive actuator input.

The 39 zero-budget substep-work ticks remain present. The independently rerun passive convergence regression reproduced the maximum absolute balance residual of `3.16253044e-21 J`, consistent with the prior numerical interpretation.

**Verified SHA-256 values**

| Artifact | SHA-256 |
|---|---|
| Pilot JSON | `7a79421e80919c72ae5ce5c597f373cd6451a6234bccfce21bb4b1762a776325` |
| Checkpoint | `0ee92e3f4ed8334d54e221d814064c24bcea7ba8815ea7d82d4d0ce9c4afc614` |
| Saved inspection | `67198d698b3a857c107363bfd3e07c05d6a761ac0a99345ae8f43125c3b5c023` |

**Provenance qualification:** The pilot JSON and checkpoint hashes are identical to R3. Neither pilot report embeds the producing executable hash, and cumulative stroke telemetry is unavailable after reload. I verified the supplied results and checkpoint compatibility with the current binary. I did not independently rerun all 40,000 ticks, so I cannot independently establish the historical producing binary.

[Independent conservation audit](target/astra_r4_independent/audit.log) · [Fresh executable inspection](target/astra_r4_independent/inspect/out.log)

## 6. Benchmark provenance and warm-up attribution

Both supplied clean-host telemetry summaries independently recomputed exactly, including their executable and payload hashes. All final-attempt environmental checks passed.

| Benchmark | TPS | XPBD | Verdict |
|---|---:|---:|---|
| Frozen saturation | 407.9754 | 10.07241 ms | `CLEAN_OK` |
| R2B saturation | 308.0908 | 12.61753 ms | `BENCH_GATE_FAILED`, RC 5 |

A fresh executable run reproduced the entire R2B work-diagnostics object exactly.

| Counter | Timed | Diagnostic |
|---|---:|---:|
| Pelagic quad hits | 21,137 | 21,137 |
| Legged oct hits | 16,320 | 16,320 |
| Legged budget fallbacks | 2,551 | 2,551 |
| Pelagic other fallbacks | 1 | 1 |

The six resets at [bench_r2b.rs:325–332](verification/src/bench_r2b.rs#L325) correctly exclude warm-up execution.

The genuine benchmark payload reconciles:

- `41,934 + 175 = 42,109 = 42,109 + 0`
- `2.1077456847735783 J ≤ 40.13389576579293 J`
- 215,405 audited events and zero maximum excess.

The promoted payload and telemetry ACLs grant access to both George and `CodexSandboxUsers`.

The recorded configuration distinction is also confirmed. Seed-24 used `enable_f2_same_layer_par=false`, while R2B used `true`.

I retained the supplied clean-host measurements for performance assessment because my additional executable runs occurred during concurrent compilation.

## 7. Exact commit scope

**PASS for the proposed scope** at HEAD `321e1345fc320b41cb4ff7d13ef468e5db2eef80`.

All 15 listed tracked modifications match. The two new source files remain untracked:

- `scripts/bench_ac_r2b.py`
- `verification/src/bench_r2b.rs`

Nothing is staged. `git diff --check HEAD` passes. Unrelated scratch and verification-report artifacts must remain excluded.

All supplied evidence hashes matched, and I rechecked the 17-file manifest after completing the probes.

[Exact 17-file SHA-256 manifest](target/astra_r4_independent/scope.sha256) · [Complete evidence manifest](target/astra_r4_independent/evidence.sha256)

## 8. Commit conditions

- [ ] Eliminate cache-dependent post-severance actuator-history and trajectory divergence.
- [ ] Reject contradictory pending/active actuator wire histories.
- [ ] Close the escrow-funding and audited-lane coverage acceptance gaps.
- [ ] Align Rust and Python audited-event bounds and peel-only semantics.
- [ ] Add the reproduced counterexamples to regression coverage.
- [ ] Refresh affected binary-tied evidence and include both new source files in the eventual commit.

**Do not commit Wave 2B2 yet.**

The `16384/2048` configuration remains scientifically defensible for continued Seed-24 qualification. R2B Performance Close and Batch 2B-3 biological emergence remain separate post-commit priorities.

No project source files were modified, staged or committed during this review. Independent review artifacts are isolated under `target/astra_r4_independent/`. All five sealed seeds remain sealed.