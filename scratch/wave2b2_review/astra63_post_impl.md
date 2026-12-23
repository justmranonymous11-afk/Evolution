# REJECT

**Do not commit Wave 2B2 in its current form. Do not unseal Seeds 20261226–20261230.**

The implementation has substantially improved mechanical accounting, and the two larger viral-capacity arms provide persuasive evidence that the 4096 limit distorts evolution. However, I found three concrete implementation defects and two verification gaps that prevent scientific sign-off.

I inspected the Rust source, the working-tree changes, the individual Seed-24 pilot reports, and the saved verification results independently of the compact summary.

## 1. Commit gate

| Area | Verdict | Finding |
|---|---|---|
| Funded target slew and mechanical work | Conditional pass | Recorded actuator work closes against funding. Universal coverage remains unproven. |
| SIMD/scalar equivalence | Conditional pass | Shared work formulation and encouraging existing parity tests. Resume and assay equivalence need additional coverage. |
| Opt F optical acceleration | Conditional pass | No new optical subsidy identified. Sensor-to-harvest timing remains important. |
| GNSC v15 continuity | **BLOCK** | Legged actuator history is incompletely restored, with a reachable out-of-bounds access. |
| Viral arena correctness | **BLOCK** | A stale capacity cache can incorrectly refuse allocation. |
| Viral checkpoint continuity | **BLOCK** | Diagnostic capacity and pruning settings disappear during serialization. |
| Conservation verification | **BLOCK** | The Step 9 `zero_drift` field does not verify the living-water partition. |
| Work verification | **BLOCK** | `work_unaudited_ticks` has no effective producer for missed audits. |
| Frozen files and static audit | Pass | All six frozen files match the reference commit. Static audit is clean. |

### Blocker 1 — GNSC v15 can break resumed legged mechanics

The most serious source-level defect is in [mechanics.rs:13388–13404](sim-life/src/mechanics.rs#L13388).

The restore path reconstructs:

```rust
legged_prev_q_anc_len: wire.legged_prev_q_anc_len,
legged_prev_q_node_tgt: wire.legged_prev_q_node_tgt,
```

while initializing:

```rust
prev_leg_na_u_j: Vec::new(),
prev_leg_na_f: Vec::new(),
```

The scalar gait initialization at [mechanics.rs:31348](sim-life/src/mechanics.rs#L31348) only runs when the anchor targets are absent or the node-target count differs.

A valid restored gait can therefore bypass initialization and reach line 31377:

```rust
f0_na_snap[..m_non_anc]
    .copy_from_slice(&st.prev_leg_na_f[..m_non_anc]);
```

For a nonzero number of non-anchor nodes, the source slice can exceed its empty vector.

**This is a reachable panic by static inspection.** I have not reproduced it dynamically.

There is a broader continuity problem. Previous hinge, hydro, edge, twist, strut and leg forces are reset during restoration. The balance calculation at [mechanics.rs:1688–1717](sim-life/src/mechanics.rs#L1688) uses previous forces to calculate stored energy and numerical dissipation. Restoring targets alone cannot establish identical energy accounting.

Additionally, `actuator_energy_wire()` silently returns `None` for pending remaps or inconsistent cache keys at lines 13256–13275.

The existing checkpoint and lineage reconstruction paths in [organism_wire.rs:1897](sim-life/src/organism_wire.rs#L1897) and [history.rs:472](world-server/src/history.rs#L472) cannot reconstruct information omitted from the checkpoint.

**Required before approval**

- Persist or exactly reconstruct all necessary previous forces and energy history.
- Validate actuator array dimensions against the restored topology.
- Reject inconsistent canonical actuator state during serialization.
- Exercise scalar-first resume, AVX2-to-scalar resume, zero-budget resume, topology changes and indexed lineage replay.
- Compare post-resume energy balances, targets, escrow and trajectories independently of serialized hashes.

A matching checkpoint hash cannot detect state excluded from serialization.

### Blocker 2 — Viral capacity settings disappear on checkpoint load

At [strain.rs:387–390](sim-patho/src/strain.rs#L387), both diagnostic settings are marked `#[serde(skip)]`.

```rust
pub diagnostic_cap_override: usize,
pub diagnostic_phase2_threshold_override: usize,
```

The custom serialization in [sim-patho/src/lib.rs:130–170](sim-patho/src/lib.rs#L130) preserves refusal telemetry but excludes these settings.

Consequently, a 16384-cap world can pass the pre-save audit and subsequently restore with the default 4096 cap.

- Arm 2 would contain 10,278 resident strains.
- Arm 3 would contain 10,345 resident strains.
- The restored arena would exceed its effective default cap.

The audit at [sim-patho/src/lib.rs:1546](sim-patho/src/lib.rs#L1546) would reject that state. Earlier checkpoints below 4096 could silently resume with different evolutionary constraints.

There is also a hardcoded protocol-cap check at [sim-world/src/lib.rs:2384](sim-world/src/lib.rs#L2384) that should use the effective capacity consistently.

**Required fix:** version and serialize the effective arena policy, including the pruning threshold, with explicit legacy defaults. Until supported, prevent saving incompatible diagnostic worlds.

### Blocker 3 — The O(1) refusal cache can become stale

At [strain.rs:843–849](sim-patho/src/strain.rs#L843), `ensure_capacity()` can return `false` from cached cleanliness and unchanged arena length before validating the structural snapshot.

However, the arena exposes its underlying `strains` map publicly.

The existing test at [sim-world/src/lib.rs:12081–12098](sim-world/src/lib.rs#L12081) already demonstrates direct parent mutation without changing arena length.

That creates a concrete missing regression case:

1. Fill an arena and establish a clean pruning cache.
2. Change a parent through the publicly accessible map, making an extinct ancestor removable.
3. Immediately call `try_insert_excised()`.
4. Compare against a deserialized copy and a fresh pruning session.

The warm standalone path can falsely report saturation despite available reclaimable space.

`PruneSession` has stronger snapshot validation and exclusive borrowing. I found no evidence that this particular defect caused the observed Seed-24 refusals.

**Required fix:** encapsulate structural mutation, invalidate the cache through every supported mutation path, and test warm, restored and session-backed allocation equivalence.

Also, describe the optimization accurately. The repeated saturated-refusal fast path can be O(1). Forest construction, ordered-map operations, ancestry maintenance and pruning remain size-dependent.

---

## 2. Thermodynamic and optical review

### Mechanical funding

The core implementation is scientifically defensible in several important respects.

I traced the payment and work calculations through:

- [sim-life/src/lib.rs:2502–2600](sim-life/src/lib.rs#L2502) — prepaid stroke accounting.
- [sim-life/src/lib.rs:33024–33051](sim-life/src/lib.rs#L33024) — effective work budget.
- [mechanics.rs:14754–14875](sim-life/src/mechanics.rs#L14754) — scalar mechanics.
- [proto3_simd.rs:6075](sim-life/src/mechanics/proto3_simd.rs#L6075) — SIMD work accounting.
- [legged_oct_avx2.rs:3111–3245](sim-life/src/mechanics/legged_oct_avx2.rs#L3111) — legged work enforcement.

The effective funding calculation accounts for fresh cellular payment and the change in prepaid escrow. The positive actuator work calculation uses the conjugate force and target displacement, with positive contributions accumulated separately.

The independent funding reconciliation succeeds.

| Arm | Fresh paid | Escrow only | Funded | Funded audited | Peel only |
|---|---:|---:|---:|---:|---:|
| Baseline | 147,659 | 5,356 | 153,015 | 152,615 | 400 |
| 4096/2048 | 147,658 | 5,357 | 153,015 | 152,615 | 400 |
| 16384/2048 | 158,579 | 4,346 | 162,925 | 162,925 | 0 |
| 16384/8192 | 158,579 | 4,346 | 162,925 | 162,925 | 0 |

In every row:

- Fresh payments plus escrow-only events equal funded events.
- Funded audited events plus peel-only events equal funded events.

For both larger arms, recorded positive actuator work is **0.0116508 J against 0.330633 J debited**, with zero reported excess and zero nonfinite events.

I found no demonstrated free actuator stroke in those recorded live events.

The historical baseline work-positive figure should remain excluded from direct efficiency comparisons because it predates the capture correction.

### Blocker 4 — Zero unaudited ticks is currently unreliable

`work_unaudited_ticks` is initialized, propagated and merged. I found no effective increment when a required ledger is absent or unaudited.

See [lib.rs:9262](sim-life/src/lib.rs#L9262), [lib.rs:37094–37121](sim-life/src/lib.rs#L37094), and [lib.rs:38063–38097](sim-life/src/lib.rs#L38063).

The aggregation logic processes audited ledgers and skips missing ones. Land mechanics can also bypass ledger construction under certain geometry and elevation conditions.

Consequently, the current zero value cannot establish universal coverage.

Instrument the expected mechanical dispatch **before** entering the solver. Require exactly one valid ledger per expected dispatch, including passive, zero-budget and fallback lanes. Treat missing or duplicate ledgers as failures.

### Additional thermodynamic concern — Positive work during zero-budget assay ticks

The raw reports contain a material detail absent from the compact table.

| Causal assay | 4096/2048 | 16384/2048 | 16384/8192 |
|---|---:|---:|---:|
| Preloaded `zero_budget_work_ticks` | 103 | 39 | 39 |

At [lib.rs:22623–22644](sim-life/src/lib.rs#L22623), this counter also records positive substep work when measured actuator input remains zero.

There is a plausible passive explanation involving stored energy release and numerical residuals. In the larger-arm passive control, actuator input is zero, while the constitutive residual is approximately `1.37e-7 J` and the unchanged-target solver residual approximately `2.01e-7 J`.

These observations do not establish free propulsion. They do prevent interpreting the existing closure counters as a complete thermodynamic proof.

Add a closed passive-body regression measuring kinetic and elastic energy, environmental work, physical dissipation and numerical residuals across repeated cycles. Test convergence with solver resolution.

Two further issues deserve explicit verification:

- The live fast-preparation path and the unprepared causal assay use different target-limiting procedures. Differential-test identical incoming states and budgets through both.
- The analytical land gait and articulated rendering mechanics receive the same paid gait budget at [lib.rs:37918–37938](sim-life/src/lib.rs#L37918). Establish which state is physically authoritative and ensure rendering cannot provide a second fitness-relevant mechanical benefit.

### Opt F — No demonstrated new optical exploit

I inspected `projected_optical_area_units`, the canopy attenuation calculations and the projection cache.

The implementation retains exact geometric evaluation after conservative fast rejection. Cached projected area is restricted to static geometry, keyed by organism identity, node count, graph revision and graph length. Under projected-area optics, the absorption and allocation cross-sections agree.

Relevant code includes [lib.rs:13346](sim-life/src/lib.rs#L13346), [lib.rs:13584](sim-life/src/lib.rs#L13584) and [lib.rs:13768](sim-life/src/lib.rs#L13768).

The remaining concern is temporal coupling. Phase 2 senses the available depth-resolved irradiance field, while Phase 6 settles photon capture after movement and canopy changes. An organism can encounter a discrepancy between predicted and realized resource gradients.

The A5 reports also have `enable_f2_same_layer_par = false`. They cannot independently certify the F2-specific path.

Require cached-versus-uncached equivalence across moving, static, modal, topology-changing and resumed organisms. Separately measure directional sensory predictions against subsequently settled intake.

---

## 3. Conservation and verification

### What passed independently

- `scripts/static_audit.py` returned **zero findings**.
- All **235 static-audit self-tests passed**.
- The six frozen files match `7c0d4f9` exactly.

Those files are `verification/gates.toml`, `sim-world/src/flux.rs`, `verification/src/bench.rs`, `scripts/static_audit.py`, `scripts/bench_ac.py` and `sim-life/src/mechanics/quad_avx2.rs`.

The saved [step0_check.json](scratch/wave2b2_ac_opt/step0_check.json) also contains successful drift checks, matching single-thread and eight-thread saturation hashes, and the 512-tick checkpoint replay through tick 40,512.

### Blocker 5 — Seed-24 living-water closure is unverified

At [verification/src/main.rs:583](verification/src/main.rs#L583), `drift()` compares the eight elemental ledger totals against their initial values.

The pilot loop calls `w.step()` at line 2954. Its final `zero_drift` field at line 3160 is derived from those eight totals.

The separate living-water partition check lives in [sim-world/src/lib.rs:3303–3308](sim-world/src/lib.rs#L3303) inside `World::audit()`.

The three Step 9 runs did not save checkpoints, which would otherwise invoke the additional audit through packing.

**Therefore, the four reports establish reported zero elemental drift. The Step 9 reports do not independently establish zero living-water partition error.**

The particle audit itself is appropriately demanding. It checks integer particle totals, field slots, strain mass and host counts. Add an ownership invariant as well. Every infection-bearing host ID must resolve to exactly one live organism or dormant spore. The current carrier breakdown skips unmatched IDs at [sim-world/src/lib.rs:3597–3601](sim-world/src/lib.rs#L3597).

Require explicit report fields for:

- All eight signed elemental deltas.
- Living water and organic partition deltas.
- Particle partition delta.
- Orphan and duplicate host ownership.
- Full `World::audit()` success.

I attempted an independent fresh `step0-check`. The environment's approval request failed before execution because the command requires writing a report. I therefore relied on the saved replay and test results for that portion of the review. I did not run a fresh Rust test suite or simulation.

---

## 4. Viral capacity and dormant-spore analysis

### The 4096 cap is scientifically unacceptable for this experiment

At 4096/2048, the first refusal occurs at tick 33,632.

Of 44,130 changed daughter draws, 13,408 are refused.

**30.38% of changed daughter draws are censored.**

At the last refusal, the arena contains 4,095 extant strains and one extinct branching ancestor, with zero removable extinct records.

This is genuine capacity pressure. More aggressive removal of already-extinct records cannot solve it.

The mutation refusal implementation retains the parent identity. Excision refusal returns before the corresponding debit. I found no evidence that the reported 23,371 µmol represents destroyed mass. It measures the affected allocation flow.

The scientific bias remains substantial because the cap changes which variations can enter the population.

### Carrier accounting reconciles exactly

The omitted seventh category in the supplied table is dormant-plus-field carriage.

| Exclusive carrier category | 4096/2048 | 16384/2048 |
|---|---:|---:|
| Dormant only | 2,355 | 2,639 |
| Field only | 844 | 1,716 |
| Live only | 130 | 281 |
| Live and field | 222 | 479 |
| Live and dormant | 39 | 61 |
| Dormant and field | 220 | 305 |
| All three | 282 | 353 |
| **Total extant** | **4,092** | **5,834** |

Dormant-only carriage accounts for **57.55%** and **45.23%** respectively.

The 16,384 arms have identical reported ecological and evolutionary outcomes. They differ in retained arena history. That supports the interpretation that the pruning threshold affects historical storage without detectable biological consequences in this experiment.

It does not establish complete per-tick world-state identity.

### Recommended production policy

| Parameter | Recommendation |
|---|---|
| Arena capacity | **16,384 as the provisional production minimum** |
| Phase 2 pruning threshold | **2,048** |
| `PruneSession` | Retain after cache correctness fixes |
| Capacity refusal during scientific runs | Invalidate the affected run for biological inference |
| Dormant-only strains | Preserve while a valid carrier exists |
| Longer-horizon qualification | Compare against 32,768 on Seed-24 before freezing the policy |

The 16,384 peak occupancy of 14,396 is close to the existing 7/8 proactive pruning trigger of 14,336. Peak residency includes reclaimable history. The endpoint contains 5,834 extant strains and 4,444 removable extinct records.

The 8,192 pruning threshold offers no demonstrated biological advantage. It retains 71 additional extinct linear records and takes 21.56 seconds longer than Arm 2. Single-run timings are insufficient to establish a meaningful performance difference.

### Memory cost

I checked the compiled Rust type layouts against the source declarations.

| Storage component | Record size | Storage at 16,384 records |
|---|---:|---:|
| `MobileStrain` | 200 B | 3.125 MiB |
| `NodeMeta` | 40 B | 0.625 MiB |
| Clean snapshot tuple | 12 B | 0.188 MiB |
| `ArchivedStrain` | 48 B | 0.750 MiB |

The resident strain values alone require approximately 0.781 MiB at 4096, 3.125 MiB at 16384, and 6.25 MiB at 32768.

Moving from 4096 to 16384 therefore adds approximately **2.34 MiB of maximum resident strain payload**.

Actual process memory remains unmeasured. Ordered-map allocation, spare capacity, temporary structures, rollback copies and serialization increase the real cost. Measure peak RSS during the longer qualification run.

### Dormant spores already have a finite lifetime

The A5 age-expenditure model accrues dormant senescence at a reduced rate. See [lib.rs:905–909](sim-life/src/lib.rs#L905), [lib.rs:15023–15042](sim-life/src/lib.rs#L15023) and [lib.rs:42864](sim-life/src/lib.rs#L42864).

A spore entering dormancy with zero accumulated damage would reach the modeled senescence limit after approximately **455,168 ticks**. Existing accumulated damage shortens that interval.

Consequently, a 40,000-tick experiment cannot characterize the long-term equilibrium of these dormant reservoirs.

The simulation retains infection state through dormancy. I found no independent dormant-particle clearance process. Expiry and host-death handling provide a modeled return path.

**Keep the current dormant-carrier semantics for this batch.** Introduce no age cutoff, singleton deletion, random clearance, or cap-triggered spore mortality.

Measure dormant cohort residence, wake-up, expiry, retained mass and release through the existing ledger. Evaluate any future change to the abstract dormancy model separately from the computational capacity decision.

One additional artificial selection pressure deserves attention. [sim-patho/src/field.rs:314–358](sim-patho/src/field.rs#L314) retains a bounded local set of particle strains and transfers overflow to detritus. This can conserve every element while preferentially removing rare field occupants. Report that overflow separately from global arena refusals.

---

## 5. Seed-24 scientific diagnosis

The larger arms expose a more fundamental problem than viral saturation.

**The simulation produces paid movement, but the population rarely assembles and retains the complete inherited machinery for useful directional movement and active feeding.**

### A. The neuromuscular bottleneck occurs before successful swimming

The raw D5b records give the following progression.

| Developmental stage | 4096/2048 | 16384/2048 |
|---|---:|---:|
| Motile graph and muscle-qualified births | 353 | 166 |
| Mature, unanchored, three-node organisms | 335 | 159 |
| Neuromuscular-qualified organisms | 7 | 5 |
| Strict paid movers | 2 | 2 |

At 16,384, only **5 of 159** mature candidates enter Stage 3.

Among those five:

- Three have inherited drive weights.
- Zero have inherited turn weights.
- Zero acquire expressed turn weights during observation.

The two strict movers are also related.

| Organism | Stage 4 entry | Last seen | Outcome |
|---|---:|---:|---|
| 17799 | 14,337 | 19,159 | ATP starvation |
| 18827 | 14,849 | 17,119 | ATP starvation |

Organism 17799 is a parent of 18827. Both have drive and lack turn. Both have zero recorded viral involvement. Only one reproduced after entering the strict paid-mover stage.

Both disappeared more than 14,000 ticks before the first 4096-cap refusal.

This substantially weakens any claim that viral arena saturation explains the initial failure of active swimming.

The broader `19/43` reproduction result remains encouraging, but it refers to organisms with fresh paid strokes. Thirty-seven of those 43 outcomes are censored at the endpoint, and only two satisfy strict Stage 4.

It does not demonstrate 19 independently successful motile lineages.

### B. Positive taxis is primarily limited by absent steering and poor transfer

The most important correction to the headline metrics is that `top32` contains **24 fallback organisms, 13 distinct genomes, all photo-dominant**.

The strict Tier 1 cohort is empty.

The ablation reports show:

| Assay | Taxis gain | `v_ratio` |
|---|---:|---:|
| Intact, learning disabled | −5.588e-6 | 0.06476 |
| Latent turn removed | −5.588e-6 | 0.06476 |
| Latent drive removed | −9.440e-8 | 0.07461 |

Mean absolute turn command is exactly zero.

Removing the latent drive component even increases measured speed in that diagnostic. The existing controller can interfere with productive movement.

The inherited routing in [brain.rs:715–774](sim-life/src/brain.rs#L715) assigns motor channels through innovation bits and applies a hardcoded 0.15 multiplier to nondirectional scalar turn inputs. These design choices deserve a channel-availability audit. The present results do not establish that changing those constants would improve evolution legitimately.

There is another important assay distinction. [lib.rs:21515–21537](sim-life/src/lib.rs#L21515) generates diagnostic resource intake from the assay gradient. This is a controlled sensory experiment. Its fitness interpretation must remain separate from actual ecological resource settlement.

### C. Mechanical motion exists, but its direction and magnitude are inadequate

The preloaded causal assay reports:

| Metric | Result |
|---|---:|
| Mean active speed | 0.303 mm/s |
| Propulsive path length | 2.424 mm |
| Net propulsive displacement | 0.283 mm |
| Displacement along gradient | −0.214 µm |
| Headings tested | 8 |
| Organisms tested | 24 |

The `32` in the assay name denotes preload ticks.

Only approximately 11.7% of the accumulated propulsive path survives as net displacement. The heading leave-one-out range spans approximately −40 to +40 µm along the gradient.

There is no convincing directional benefit.

The speed normalization at [lib.rs:21342](sim-life/src/lib.rs#L21342) is 0.005 m/s. Consequently:

- Current `v_ratio ≈ 0.065` corresponds to approximately 0.325 mm/s.
- The frozen `v_ratio > 3.0` condition requires more than 15 mm/s.
- The population mean is approximately **46 times below the threshold**.

Positive steering alone cannot close that gap. Energy availability, actuation amplitude, deformation geometry, drag, reciprocal motion and controller interference all require separate measurement.

### D. Predation fails before contact mechanics

The larger arms provide a particularly strong diagnosis.

| Predicate | Organism samples |
|---|---:|
| Total observed | 261,209,400 |
| Bite command above 0.02 | 51,535 |
| Muscle at least 0.04 | 3,749,920 |
| Gut at least 0.06 | 11,519,167 |
| ATP at least 8,000 µJ | 260,804,178 |
| **Complete bite eligibility** | **0** |

The canonical predicate is at [lib.rs:13063–13071](sim-life/src/lib.rs#L13063).

The additional 28 near-biter organism-ticks satisfy several prerequisites while missing gut, ATP, or both. ATP is abundant in the overall population, although conditional ATP scarcity among those 28 remains unresolved.

The broadphase checked zero pairs. There is no empirical basis yet for blaming collision geometry or penetration mechanics.

The apparent heterotrophic population is also easily misinterpreted. The larger arms report 398,861 units ingested from bed detritus, five from pelagic detritus and zero active bites.

The observed heterotrophs are consistent with successful detrital feeding. Active predation remains absent.

### E. Population and modal caps are major confounders

The larger arms contain:

- 179,512 modal active-cap rejection checks.
- 163,109 otherwise eligible modal rejection checks.
- 5,791 distinct rejected organisms.
- 5,905,952 unserved mature candidate evaluations across 3,310 ticks.
- 780 blocked spore wake-ups.

`cap_denied_births` counts candidate evaluations. It does not represent 5.9 million individually viable offspring.

Likewise, `spore_cap_denied` records blocked wake-ups at the live population limit. It does not demonstrate exhaustion of the separate spore storage limit.

The modal admission order at [lib.rs:49902–49974](sim-life/src/lib.rs#L49902) deserves particular scrutiny because deterministic cell and organism ordering can create systematic admission advantages.

The endpoint also contains zero active swimmers. The reported clade count is a genome-compatibility component count, which is insufficient to establish independent ecological diversification.

---

## 6. Recommended Batch 2B-3 sequence

Run these experiments **only on 20261224**, after Wave 2B2 correctness and R2B performance closure.

| Priority | Experiment | Decisive observation |
|---|---|---|
| P0 | Repair checkpoint and audit defects | Exact funded, passive and replay continuity with complete conservation reports |
| P1 | Capacity qualification | Compare 16384/2048 and 32768/2048 at 40k and 200k with zero refusals and matched biological-state hashes |
| P2 | Replay the two strict movers | Identify the ATP expenditure and resource deficit responsible for their disappearance |
| P3 | Developmental and motor-channel census | Determine where drive, turn, neural tissue and muscle fail to coexist |
| P4 | Steering and propulsion decomposition | Separate directional sensing, command generation, paid deformation and forward translation |
| P5 | Bite eligibility decomposition | Identify the exact missing joint prerequisites before investigating contact geometry |
| P6 | Population and modal admission sensitivity | Quantify computational exclusion, ordering bias and reproductive opportunity |
| P7 | Ecological transfer | Establish whether useful paid movement improves realized intake, survival and descendant production |

### Essential experimental controls

**For taxis**, use mirrored initial headings and gradient polarity, flat fields, passive controls, matched scalar histories, inherited-controller resets and isolated drive/turn ablations. Record results by distinct genome and lineage. Preserve the strict cohort separately from fallback diagnostics.

**For movement**, measure ATP paid, escrow change, commanded and realized target displacement, positive work, dissipation, forward displacement, yaw, net-to-path ratio and realized food gain. Compare live and assay mechanics from identical states.

**For predation**, record the complete joint predicate at the actual decision phase. Split the 28 near-biter events into missing-gut-only, missing-ATP-only and both-missing categories. Trace tissue inheritance and expression before changing any interaction rules.

**For computational caps**, conduct one-factor-at-a-time diagnostic runs with expanded modal admission and live-population capacity. Track unique excluded organisms, ordering, reproductive opportunity and actual vacancy utilization.

**For evolutionary success**, require replicated descendants inheriting useful behavior. Reproduction following a stroke is an association. A causal advantage requires matched comparisons accounting for resources, location, ancestry and censoring.

Do not introduce steering bonuses, forced predator founders, free actuation, favorable sensor signs, selective mortality, relaxed bite thresholds or a reduced speed gate to manufacture progress.

---

## 7. Final release conditions

Before returning `APPROVE_WAVE2B2_COMMIT`, I would require:

- [ ] Complete v15 actuator-state continuity, including legged scalar fallback.
- [ ] Versioned viral-capacity and pruning-policy continuity.
- [ ] Correct standalone and session-backed pruning cache invalidation.
- [ ] Independent expected-versus-observed work audit coverage.
- [ ] Resolution of the zero-budget positive-substep observations.
- [ ] Explicit living-water, organic, particle and host-ownership audits in the pilot reports.
- [ ] Fresh verification results tied to the exact reviewed source and binary.
- [ ] Inclusion of the currently untracked `verification/src/bench_r2b.rs`, which `verification/src/main.rs` declares unconditionally, and the associated benchmark script where intended.

**My production recommendation is 16384/2048, subject to checkpoint repair and longer-horizon qualification.** Preserve dormant carriers under the existing modeled senescence rules.

**My scientific diagnosis for Batch 2B-3 is failure of joint developmental expression, steering availability, sustainable propulsion and feeding eligibility.** Viral saturation is a separate, demonstrated evolutionary distortion that should be removed as a confounder.

No repository changes or commits were made during this review. All five sealed seeds remain untouched.