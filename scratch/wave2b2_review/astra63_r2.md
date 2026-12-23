**VERDICT:** `REJECT`

Wave 2B2 has resolved the original viral-capacity, checkpoint-resume, host-ownership and elemental-conservation defects. However, independent regression probes reproduced two mechanical accounting and scientific-equivalence defects. The R2B verification wrapper also accepts contradictory work evidence.

**Do not commit yet.** Performance and ecological emergence are excluded from this rejection.

## 1. Blocking defects

### B1 — Limb severing silently discards stored mechanical energy

**Confirmed dynamically.**

In [mechanics.rs:9508–9606](sim-life/src/mechanics.rs#L9508), `remap_survivors()` clears legged actuator energy and force history without including the discarded leg energy in `last_structural_energy_loss_j`.

I reproduced this using the six-node walker from the new v15 continuity regression, after three funded gait steps and one distal limb severance.

| Quantity | Measured |
|---|---:|
| Stored edge energy before severance | 3.81832944e-8 J |
| Stored leg actuator energy before severance | 5.05640681e-7 J |
| Stored leg actuator energy afterward | 0 J |
| Recorded structural energy loss | 3.81832944e-8 J |
| **Unaccounted discarded leg energy** | **5.05640681e-7 J** |

The recorded loss accounts exactly for the edge energy alone.

There is a related hinge-history defect. The remap preserves surviving hinge targets and energies while dropping their forces at [mechanics.rs:9557–9565](sim-life/src/mechanics.rs#L9557). Reconciliation restores those energies into a zero-initialized force array at [mechanics.rs:13110–13131](sim-life/src/mechanics.rs#L13110).

My eight-to-seven-node swimmer probe confirmed retained hinge energy of `1.28692830e-16 J` with every surviving hinge force equal to zero. The subsequent elastic-energy ledger differed from the independently calculated stored-energy change by that same amount. This smaller discrepancy remained within the numerical tolerance.

The existing topology checkpoint test passes because both trajectories inherit the same already-modified mechanical state.

**Required correction:** account for discarded leg energy, preserve consistent surviving force/energy pairs, and add an independent pre-edit versus post-edit energy regression.

### B2 — Partial-budget live mechanics and causal assays still diverge

**Confirmed dynamically in optimized and unoptimized temporary test builds.**

The new [fast_prep_vs_unprepared_cpg_differential_parity](sim-life/src/mechanics.rs#L49607) regression explicitly skips work and actuator-state equality for the partial-budget case at lines 49658–49672. It only requires both paths to clamp.

I repeated that fixture with identical incoming states and additional measurements.

| Budget | Live fast-prep positive work | Unprepared assay positive work | Maximum node-coordinate difference |
|---|---:|---:|---:|
| 0 J | 0 | 0 | 0 |
| 1e-7 J | 2.17169045e-8 J | 9.22212085e-8 J | 45.87 µm |
| 1e-6 J | 1.92984761e-7 J | 2.99102664e-7 J | 88.02 µm |
| 2e-6 J | 3.51489857e-7 J | 4.31868003e-7 J | 44.25 µm |
| 1 J | 5.44017263e-6 J | 5.44017263e-6 J | 0 |

Both partial-budget paths respect their funding limits. Nevertheless, at `1e-7 J`, the assay realizes **4.25 times** the positive actuator work of the live path.

The cause is visible in [mechanics.rs:14058–14138](sim-life/src/mechanics.rs#L14058) and [mechanics.rs:14140–14260](sim-life/src/mechanics.rs#L14140). The unprepared path performs a parametric predictor and bisection. Fast preparation starts with the full candidate and relies on transactional retries.

Live dispatch uses fast preparation at [lib.rs:32085](sim-life/src/lib.rs#L32085). The causal assay enters through the unprepared path at [lib.rs:22648](sim-life/src/lib.rs#L22648).

**Required correction:** use the same accepted-target selection procedure for live and causal mechanics. Require partial-budget parity for realized targets, work, positions and velocities.

This is a scientific validity blocker because the subsequent emergence experiments depend on the causal assay representing live propulsion.

### B3 — R2B verification can certify impossible work totals

All ten supplied wrapper fault-injection tests passed independently. I added three further synthetic cases using the same passing timing template.

| Injected inconsistency | Actual wrapper result |
|---|---|
| 41 J positive work against 40.1338958 J debited | `CLEAN_OK`, RC 0 |
| 2.1077457 J positive work against zero debit | `CLEAN_OK`, RC 0 |
| Zero funded audited ticks with 2.1077457 J positive work | `CLEAN_OK`, RC 0 |

[scripts/bench_ac_r2b.py:151–185](scripts/bench_ac_r2b.py#L151) checks that both energy totals are finite and nonnegative but never reconciles them.

**Required correction:** reject contradictory aggregate work totals and expose sufficient funding counters to independently verify the funded-event identity. Preserve genuine closure failures as RC 5 evidence.

The supplied untampered R2B payload passes these aggregate consistency checks. The defect concerns the reliability of the verification gate.

## 2. Verified scientific and conservation evidence

### Seed-24, 40,000 ticks, 16384/2048

I directly parsed the [pilot JSON](scratch/wave2b2_fix/arm_16384_2048/pilot_20261224_40000.json) and independently reloaded the [saved checkpoint](scratch/wave2b2_fix/arm_16384_2048/pilot_20261224_40000.gnsz) using the release executable. The fresh inspection matched every field in the saved inspection report.

| Invariant | Verified result |
|---|---:|
| Eight elemental deltas | All exactly zero |
| Living water delta | 0 µmol |
| Living organic delta | 0 µmol |
| Particle partition delta | 0 µmol |
| Orphan infected hosts | 0 |
| Duplicate host owners | 0 |
| `World::audit()` | Pass |
| GNSC version | 15 |
| Provenance notes | Empty |
| Resident strains | 10,278 |
| Extant strains | 5,834 |
| Peak occupancy | 14,396 |
| Capacity refusals | 0 |
| Restored capacity / threshold | 16,384 / 2,048 |

The conservation implementation at [sim-world/src/lib.rs:3587–3635](sim-world/src/lib.rs#L3587), [sim-patho/src/lib.rs:1552–1641](sim-patho/src/lib.rs#L1552) and [verification/src/main.rs:3160–3169](verification/src/main.rs#L3160) addresses the original partition-verification blocker.

### Mechanical funding

The live Seed-24 evidence reconciles exactly.

| Metric | Verified result |
|---|---:|
| Fresh paid ticks | 158,579 |
| Escrow-only ticks | 4,346 |
| Funded ticks | 162,925 |
| Funded audited ticks | 162,925 |
| Peel-only ticks | 0 |
| Total audited ticks | 4,545,012 |
| Debited work | 0.33063255454 J |
| Positive actuator work | 0.01165079870 J |
| Closure violations / unaudited / nonfinite | 0 / 0 / 0 |
| Maximum excess | 0 J |

The expected-versus-observed reduction at [lib.rs:14714](sim-life/src/lib.rs#L14714) correctly detected the supplied missing, unaudited, duplicate and unexpected ledger cases.

I found no demonstrated unpaid actuator stroke in these recorded live events.

### Passive-body thermodynamics

The independently rerun [closed passive-body regression](sim-life/src/mechanics.rs#L49430) produced the following results.

| GS sweeps | Maximum unchanged-target residual |
|---:|---:|
| 2 | 5.66037920e-13 J |
| 8 | 7.83181441e-14 J |
| 32 | 2.56301557e-15 J |
| 64 | 7.58028181e-17 J |

Backward-Euler dissipation decreased from `1.98780939e-10` through `9.94460248e-11` to `4.97743112e-11 J` as substeps increased from 4 to 8 to 16.

Maximum absolute balance residual was `3.16253044e-21 J`. Actuator work remained zero, mechanical energy decayed, and physical dissipation was positive.

The Seed-24 preloaded assay still reports **39 zero-budget work ticks**. Its passive control records zero actuator input, zero balance violations and zero unexplained positive energy across 196,608 accepted substeps. The convergence evidence supports a numerical explanation for positive substep work. I withdraw that original concern as an independent blocker.

One remaining diagnostic limitation is that scalar and SIMD legged ledgers assign substep work directly from actuator work at [mechanics.rs:30589](sim-life/src/mechanics.rs#L30589) and [32340](sim-life/src/mechanics.rs#L32340). Their parity test therefore cannot independently establish legged substep-work equivalence.

### Regression and replay verification

I independently reran **57 existing targeted Rust tests**, all passing, including:

- `gnsc_v15_legged_walker_scalar_oct_and_zero_budget_resume_continuity`
- `gnsc_v15_active_legged_walker_history_replay_roundtrip`
- `gnsc_v15_post_topology_edit_roundtrip`
- `gnsc_v15_rejects_malformed_actuator_energy_wire`
- `gnsc_v15_diagnostic_viral_policy_roundtrip_and_v14_defaults`
- `policy_validation_and_64_64_to_64_63_linear_refusal_cache_parity`
- `wave31_astra_w30_remediations`
- Both audited SIMD parity regressions
- Optical cache equivalence with F2 enabled and disabled
- Analytical land-state rendering invariance

I also verified the following independently.

- Release executable SHA-256 exactly matches `0A25E0FD7E9AE6CBB74484183E93A83A30377FBACEC6760CE59023B73775A197`.
- Both benchmark sidecars match their executable and payload hashes.
- The saved workspace test log totals **544 passed, zero failed, three ignored**.
- Static audit returned zero findings and 235/235 self-tests.
- All six frozen files match `7c0d4f9`.
- The cap-63 CLI check returned RC 1 and created zero checkpoints.
- Fresh `step0-check` reproduced both thread-count hash pairs, all three zero-drift results, the pinned `26e108ffa161…` replay hash and 124 preserved sexual-spore parentages.

I did not rerun the entire 40,000-tick simulation or full workspace suite. My additional mechanical probes ran against temporary source copies.

## 3. Confirmed next priorities post-commit

### R2B Performance Close

| Benchmark | TPS | XPBD | Result |
|---|---:|---:|---|
| Frozen saturation | 404.51 | 10.0169 ms | Pass |
| R2B saturation | 302.82 | 12.4892 ms | Performance failure |
| R2B target | ≥400 | ≤10.12 ms | Outstanding |

The R2B work diagnostics and timed hashes agree. The throughput shortfall remains a separate post-commit task.

I also confirmed a benchmark attribution error in [bench_r2b.rs:318–328](verification/src/bench_r2b.rs#L318) and [435–440](verification/src/bench_r2b.rs#L435). The reported timed SIMD counters include eight warm-up ticks.

| Dispatch | Reported | Warm-up | Actual timed window |
|---|---:|---:|---:|
| Pelagic quad | 23,857 | 2,720 | 21,137 |
| Legged oct | 18,360 | 2,040 | 16,320 |

Both paths remain exercised. Correct the attribution during Performance Close.

### Batch 2B-3

Retain Seed-24 exclusively. The fresh evidence confirms the developmental funnel of **166 → 159 → 5 → 2**, an empty strict taxis cohort, `v_ratio = 0.06499`, and zero active bites.

Prioritize neuromuscular co-expression, steering availability, sustainable propulsion, complete feeding eligibility and modal/population-cap sensitivity after mechanical correctness is restored.

## 4. Commit conditions

Before approval:

- [ ] Repair structural mechanical-energy accounting.
- [ ] Establish partial-budget live/assay equivalence.
- [ ] Close the R2B contradictory-work-evidence acceptance gap.
- [ ] Include the currently untracked `verification/src/bench_r2b.rs` and `scripts/bench_ac_r2b.py` in the commit.
- [ ] Refresh affected regression and binary-tied verification evidence.

**The 16384/2048 capacity configuration remains scientifically defensible for continued Seed-24 qualification.**

No repository source changes or commits were made during this review. Seeds `20261226..=20261230` remain sealed.