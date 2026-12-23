# Genesis Engine v2.1 | Stage-C1c review and proposed pilot contract

**Decision at cf5d409 · 15 December 2026 · Reject advancement.** Freeze the old exploratory branches, including the 64,576 to 120k extension and the 15-window factorial. Authorize one candidate build, mechanism tests, and five fresh 40k worlds. Withhold Gate 1 sign-off, Gate 2A, and release-default promotion.

**Freeze all four requested flags ON in the candidate only.** Keep the bite predicate, ATP prices and basal behavior intact. Test one ecological mechanism, accessible food must cover maintenance, together with one inheritance hypothesis, that ancestral regulatory linkage limits coexpression. Match the benchmark to the pilot. The pilot is a test of the combined build.

## 1. What survived review

I compared the six raw persistence JSONs, summary, stored references, and the 20 repaired C0–C3 40k JSONs. The two specified commits change only `verification/src/main.rs`. There were 90,112 continuation ticks, 28 samples, 64 trace rows, and 20 matched one-step pairs. The recorded atomic checks and the four reported error counters were clean. The saved hashes match 6 starts, 4 offsets of 4,096 and 5 offsets of 8,192. C2_28 D has no stored 44,096 comparison here. C1_27 starts at 48,192. The runner checks the nonfinite delta but omits a hard assertion on the clamp delta. The accompanying audit checks both.

These are file comparisons. They do not regenerate checkpoint hashes or establish per-tick ATP closure. For reproduction, run `python -B scratch/astra_c1c_audit.py` from the repository. The script accepts an alternative persistence directory with sibling `stage_c1_repaired_2x2`.

| Evidence | What it supports | What it cannot establish |
|---|---|---|
| C2_28 | At 56,384 the living A/B/C/D counts are 0/1/0/0, the living focal difference is zero, and the interaction is −1. Six dormant descendants remain in A. | No persistent living advantage. The interaction in one selected world is not a population effect. |
| C1_26 | Six living descendants trace to 87971. Earlier A outlasted focal-off C at 48,192. Final A has three individually Tier-1-eligible descendants but needs at least four for the canonical Tier 1 cohort. CC4 is Tier 2, ratio 0.214569, 6/8 positive rotations. | The later A-only continuation cannot estimate a sustained treatment effect. A surviving lineage does not imply inherited effective taxis. |
| C1_27 | Three same-family, same-cell wakes with zero recorded intake. All reached five nodes and returned to cysts of mass 10, the structural floor for five nodes. Two had zero historical fixation, one had 889. | This is a strong counterexample to the cue rule. It is one clustered event, insufficient to identify the trigger that was necessary, the optical cause of darkness or a general cause of mortality. |

### Three measurement traps

1. **Stored carbon can look like successful feeding.** In C2_28 A, 86/121 “mismatches” recorded any new fixation. All 21 birth credits from that group came from episodes starting at mass ≥48. Four recorded no new fixation. All eight other birth credits came from ID 108738, with zero paid strokes in that episode. The ledger pools photo and chemo fixation. It cannot show continuous chemo uptake or that the new intake financed division. Encystment preserves total biomass while the one-node reset reduces both the structural floor and reproductive threshold. This can change what the organism is allowed to spend even with perfect atom conservation.
2. **Reproduction is undersampled.** In C1_26 A, six episodes logged births. IDs 110364 and 113526 each had two despite `reached_repro_mass=false`. At least 6/225 qualified. The observer samples surviving parents after allocation. It can also miss terminal-step intake. The two “active paying reproductive” descendants are lifetime set intersections. One, 97443, ends at one node, mass two, speed zero. The cumulative cap counters rose by 52,208,150 spore candidates and 101,365 birth candidates from 40k to 56,384. World denial totals are cumulative repeated candidate events. The 225 focal episodes have only 11 recorded post-wake cap denials.
3. **Selection and activity are different variables.** `motile_ge08_neural_gt002_n` omits the drive requirement. The actual selector adds a drive command or weight, requires at least four, then sorts by size and ID and truncates to 32. The 41 for C1_26 is at 44,096. It was 11 at 40k. The 5 and 51 focal founders are swimmer cohorts. The initial assay cohorts are 11 and 32. The observer measures PAR after placement, while readiness tests the pre-placement spore. The placement search can move a cyst to another depth plane. Do not infer a unique wake trigger from post-step fields.

Source anchors at this revision are `verification/src/main.rs` 11494–11510, 11868–11946, 11955–11988, 12063–12104, 12204–12215 and 12953–13006, and `sim-life/src/lib.rs` 14129–14187, 32351–32368 and 33995–34122.

## 2. One energy budget for germination and subsequent life

All rates below use one aquatic ecology update, eight world ticks or 0.25 seconds. Carbon is in µmol organic equivalents and energy is in µJ. The constants are the engine's constitutive assumptions. Conservation alone cannot determine real germination kinetics, tissue prices or an optimal decision horizon. The following is a falsifiable local model with no new phenotype or food thresholds.

### Why the nominal chemo match fails

A one-node unstressed active organism needs at least 54,000/150,000 = 0.36 C per update aerobically. For the 222/225 C1_26 episodes with chemo 0.14771354, the *best possible* one-node chemo supply in a vent is 0.287155 C, or 43,073 µJ. Outside vents the bound is 0.086147 C, or 12,922 µJ. Both assume ideal temperature, no shading or acid loss, enough substrates, and aerobic conversion. Other pathways or reserves must cover the deficit. The vent bound does not apply unchanged after growth.

Among the 117 ATP deaths the median starting biomass was 12, peak node count two, active duration 175 ticks and total stroke bill 3,532 µJ. Sixty-nine had no recorded new fixation. At B=12 and n=1, ten mobilizable units cover at most 27 full base bills aerobically without intake. A new node protects two more units, costs 20,000 to synthesize and adds 5,500 per update. The three cell-674 stroke bills together are only 20,156, less than half one full basal bill. The histories implicate weak intake, reserve depletion and growth, with individual oxygen, substrate competition, damage and pathogen costs unresolved. Do not reduce stroke prices based on these data.

### Proposed readiness computation

**Location and timing.** Build a read-only candidate at the actual spore position with the exact one-node developmental state that `born` will produce. For the new aquatic mode require a finite, geometrically valid wet position and the existing viable thermal interval [252,345] K. Use the existing clearance test there. Defer an obstructed wake. Do not search depth planes for a richer site or teleport out of shade. Only spores already dormant at the start of L1 may compete. Exclude terminal senescence first. No new 64-tick timer, 274 K gate or PAR/H₂S/food trigger enters this budget. Keep the legacy mode for old snapshots.

**Continuous offers.** Extract the live optical, transport, temperature, maintenance, chemistry and encounter kernels once. For a hypothetical insertion recompute the affected cell's Beer–Lambert allocation, including self shading, existing competitors, crowd and P2 quadrant weights. Use no actuator slip or future prey. Let Φ be allocated absorbed photons in the live kernel's units. It already contains photo expression. Let U = exp[−((T−291)/23)²], F be acid fixation efficiency, I photoinhibition, N the live 3D NP factor, Sh live transport, S live shading, X exposed nodes and V vent activity. With H the local normalized sulfide, V is clamp(0.5+0.5H,0.2,1.5) at vents and clamp(0.08H,0,0.45) elsewhere.

```text
p0 = 0.36 × photon_ratio × 1.55 × Φ × U × clamp(N Sh,0,3) × F × I
c0 = 0.36 × 3.6 × chemo × V × S × X × U × F
```

Both outputs are carbon. Chemo reaction extent is c0/2. Use remaining cell amounts following real drawdown and global ledger headroom. For a single candidate let D be the minimum of available CO₂, NP and water after local/global caps. Use the same photo-first order as live metabolism. For fresh integer stocks the continuous upper envelope is

```text
p = min(p0,D)
h = min(c0/2, H₂S_available, floor(D/2), (D−p)/2)
J = p + 2h + d
r = min(J, O₂_available + p, 4)
f = min((J−r)/2, 4)
Y = 150000 r + 30000 f
```

Here d is the **accessible, competed** continuous detrital offer from section 3. Include only actual near-bed patches and contact with currently accessible moving parcels. A dormant spore has no old trajectory claims. For a stationary probe use instantaneous relative parcel flux at its current location, zero when no parcel overlaps. Never credit cell POM totals, a past pass, predicted prey or the spore's own body. Apply product headroom to each extent. The oxygen from p is counted once. The two-carbon gate uses integer donor stocks before any relaxation to mean rates. The envelope is an upper bound on a single update at the current stock, not an estimate of environmental replenishment. Do not accumulate it over ticks. Fermentation yields 15,000 per carbon, not 30,000.

Compute M from the same full active bill as live metabolism. Preserve the existing integer rounding per term in this batch.

```text
M = 54000 + 5500(n−1) + floor(1200 neural) + floor(1500 muscle)
    + Σ floor(900 max(x−0.10,0)) for x in {photo, chemo, gut}
    + lipid upkeep + acid pumping + UV repair
```

**Decision.** Admit only if Y ≥ M and a dry run of the exact integer first active L1 can pay M with ATP starting at zero, original biomass and zero fresh uptake residues. The continuous test funds steady maintenance from external flux. The dry run allows reserves to bridge quantization and rejects an infeasible first payment. Use the actual clamped demands and capacities, including global caps. Neither test posts a reaction. Equality affords maintenance only. Growth, division and actions still have to pay separately. This deliberately conservative rule can exclude reserve-financed dispersers and obligatory hunters without accessible starter food. Record those rejected cases. It is a one-interval estimate, never a survival guarantee.

**Contention.** At the post-death, post-remineralization snapshot, group candidates by cell. Use deterministic tick-rotated order independent of phenotype. Test each tentative set jointly, including residents in share calculations, with shared donor budgets, one photon allocation and integer reaction limits. Retain a candidate only if every selected wake still passes. Use one plan of IDs and positions for vacancy reservation, placement and commit. Reserve geometry against new births. Revalidate against accepted newborns before commit, release failed reservations and refill from deferred candidates without repeating any transfer. Preserve the current vacancy policy. A failed preview must not alter RNG streams, chemistry, telemetry of realized consumption, carry, or the world hash. Count distinct rejected IDs separately from repeated opportunities. Cache by genome and affected cell, invalidate on occupancy, geometry, light or stock changes. Do not rebuild a world or a brain for every denied cyst.

Key code is in `sim-life/src/lib.rs` 8390–8449, 9962–9997, 18175–18207, 29503–29565, 29666–29686, 29777–29796, 29893–29960, 30414–30461 and 31729–31776. Replace all three readiness uses at 32557, 32600 and 33785.


### Conserved wake and development

**Keep zero ATP.** With normal oxygen and B>2 a first one-node respiratory event already converts 1 C into 150,000 µJ, leaving about 96,000 after base maintenance. The wake is appended after metabolism. Keep it unfunded until actual catabolism occurs. Preserve identity, parents, birth tick, generation, genome, B, autotrophic provenance, lifetime counters, damage in both modes, and aging state. Initialize one built node, zero motor output and no unearned fractional claims. Stale patch, contact or actuator claims must not survive encystment.

**Use an explicit unactivated state shared with newborns.** A new propagule may passively drift until the first activation event. The state can only change from unactivated to active during that episode. Lifetime counters are never reset. While intact, aquatic, unanchored, one-node, without load-bearing contact, damage, a severed stump or a mature mass, it can pay the existing settling bill

```text
Mq = floor((54000 + acid_pump)/16) + lipid_upkeep + UV_repair
```

only for an interval with no committed carbon gain and no active work. In that state suppress neural updates, actuators, bites, signaling, attachment, repair beyond charged upkeep, growth and division. Passive transport and fractional extracellular exposure can proceed. The first committed fixation or ingestion, actual mechanical contact, injury, or loss of the settling conditions latches full maintenance **for that same interval**, before optional work. Count all sources, including prey. Suppress discretionary work until full maintenance has been settled. Continue mandatory hazard and host debits and book the full bill in any interval with such activity. Never alternate bills on later barren intervals. Fund Mq from real carbon. Age the organism as active. No discount is available simply because an individual has just woken. For an implementation that cannot enforce those exclusions, bill full M from wake.

**Integer settlement.** After real grants let A be ATP, B biomass, n built nodes and m the bill in force. Let ceil₊ round a nonnegative deficit upward and return zero on zero. With local and global reaction caps implicit, use

```text
target = m + (0 if unactivated else 20000)
R = min(4, max(B−2n,0), available_O₂, ceil₊((target−A)/150000))
F = min(4, floor(max(B−2n−R,0)/2), ceil₊((m−A−150000R)/30000))
B' = B−R−2F
A' = A+150000R+30000F
paid = min(A',m)
```

Clamp negative deficits to zero. The 20,000 is a reserve target. Debit synthesis only when construction occurs. Use committed extents from `Reaction::Respiration` and `Reaction::Fermentation`, updating local dissolved stocks, global pools, heat, autotrophic share, lifetime totals, ATP spent and senescence exactly once. Apply normal failure handling if paid < m. No ATP loan. Under the current heat convention, R posts 330,000 µJ and F posts 930,000 µJ per extent. This is the engine's heat convention. Atomic and ATP closure do not establish thermodynamic closure of methane or the entire biosphere.

**Protect the structural floor through the reset.** Add a serialized tag L for dismantled structural carbon inside B. This is a bookkeeping subpartition, never a new ledger pool. At encystment add 2(n−1) to L as n becomes one. Invariant 0 ≤ L ≤ B−2n. No mass transfer or ATP arises from tagging. Regrowth relocks up to two tagged units per new node and pays the full synthesis price. Catabolism can consume tagged material at the usual yield. Debit the tag first on actual reserve destruction, never credit ATP for relabeling. Reconcile losses against the surviving structural floor. Use B−L for maturity and for *both* sexual and clonal mass contributions, preserving the existing subtraction of 2(n−1). Leave the tag with the parent. Newborn tags start at zero. This conservative allocation assumption prevents a 32-node, 64-C starving body from becoming a one-node, 64-C reproductive surplus by cycling. Genuine reserves remain usable. Log actual pre-encystment n to establish how frequently this route matters.

**Growth.** Keep the existing spatial, cadence, maintenance and synthesis checks. Before a bud at n+1, require enough reserve after the real synthesis debit to cover one full next bill in the current medium without borrowing unearned intake. Evaluate the same R,F affordability calculation with B', floor 2(n+1), ATP A'−paid−20000 and the proposed body's M. This is a dry feasibility check. Do not debit the next interval twice. Charge real strokes at their existing quadratic price. Record rejected buds, especially delayed first motility. This extra solvency condition is a testable developmental assumption and could reduce access to multicellularity.

**Encystment symmetry.** The production entry path also contains a hidden photo 0.05 and gut/chemo 0.02 classifier. Replace the cold/dark specialist branch with a local energy deficit using the hypothetical one-node budget Y < M₁, evaluated before any cyst state change and with the failing body removed from the optical calculation. Preserve existing aquatic ATP failure, viable temperature, minimum cyst mass of 10, capacity and terminal-death priority. A full bank cannot erase a death. Preserve dormant age accumulation and expiry. Monitor entry rate, bank occupancy and sterile-world reseeding explicitly. The minimum cyst mass, settling factor, tissue surcharge anchors and caps are inherited model assumptions. None is an inferred universal constant.

Relevant paths are `sim-life/src/lib.rs` 30472–30659 and 31836–32155, 31082–31136, 32264–32368, 32918–32974 and 33829–33852. Stoichiometry is in `sim-life/src/reactions.rs` 31–65. Version new serialized state. Historical replays should use their old laws. Do not assign fabricated structural histories to legacy cysts.

## 3. Make integrated behavior accessible without specifying it

### What the data identify

C1 and C2 are ten trajectories paired over **five** seed values. Among 2,293,328,440 end-of-tick live observations, 62,121 pass the joint predicate. Of these, 62,113 are C1_29 and eight C2_27. C1_29 yielded 7,682 attempts, 154 contacts, 56 bites and 12 deaths. The other positive repaired arm, C3_29, produced three deaths on the same seed. The eight zero trajectories have different denominators. Neither organisms repeated over ticks nor rotations provide independent replication.

- C1+C2 recorded 2,540 Stage-3 entrants. Only 43 had both inherited drive and turn rows. C1_26 had 211 drive and zero turn among 214, C2_28 had 1,013 drive and 28 both among 1,017. Of 681 C2_28 Stage-4 payers, 610 died of ATP starvation by 40k and 85 reproduced after a stroke. Stage-3 thresholds are stricter than bite thresholds. In fact C1_29 logged zero Stage-4 payers despite its kills.
- Among the capped early Stage-3 snapshots, C2_27 has 24 gut-qualified entrants out of 32. All 24 had zero nonzero weights in both recorded motor matrices. This is a useful counterexample to any assertion that coexpression suffices. The snapshots are first arrivals, not a random sample.
- The marginal counts do not locate the missing conditional intersection. In particular P(ATP sufficient) of 99.50% says little about the conditional probability of ATP sufficiency among commanded wet organisms with all three tissues. The post-step observer also misses transient eligibility at swept capture. A kill can come from an anchored or one-node biter or a collision with a drifting relative. Bite eligibility does not require swimming.
- The current assay divides mean horizontal path speed in still water by 0.005 m/s. A ratio over 3 means over 0.015 m/s in that assay. It feeds a simplified reserves signal and periodically respires assay biomass. A small positive shuffled difference with no turn row can reflect speed modulation. It does not prove steering, resource capture or field advantage.

See `verification/src/main.rs` 2055–2065 and 4010–4203, and `sim-life/src/lib.rs` 9548–9556, 14401–14746, 26307–26324, 27307–27420. Measure the complete joint bitmask at birth, first built stage, pre-contact capture and settlement. Include wet/live, gut, muscle, neural, action, ATP, anchoring and node count. Separately log inherited bite row, live row, actual command, approach velocity, paid displacement, contact, failed cost, penetration, assimilated prey C, kill and later offspring. Report unique IDs, genomes, lineages and exposure time. One ID can contribute many consecutive samples.



### Feeding mechanics to change

The 4×4 bed supplied 3,059,947 of 3,062,863 detrital carbon units in C1+C2 (99.905%). This split does not identify who moved. Currently the lowest point of the body can make the entire organism feed at its final COM patch. Accumulated bed displacement and patch mask are cleared. The gut calculation falls back to root expression when it differs from the developed root. Pelagic contact uses trajectory segments, but a near-zero relative speed gets 0.05 sweep, whereas a speed just above 10⁻⁶ gets about 0.000067. Any hit can receive the whole overlapping segment time. The live photic transport benefit from slip is at most +0.12 in Sh, zero for one node, and also available from external flow. Such flow is a legitimate resource, not evidence of motor work.

At B=24 and gut=0.06 the maximum detrital throughput is 0.21 C per L1 versus 0.36 for basal aerobic maintenance. Even infinite detritus cannot support that one-node pure grazer. The saturated lower bound on gut at birth mass is 0.36/3.5 ≈ 0.103, rising to 0.247 at mass 10. These are consequences of the rate law, **never new gates**. At the other extreme a larger gut in a rich stationary patch can saturate cheaply. Adding a swimming reward would conceal that ecology.

**Implement one local uptake kernel.** For built nodes i only, vᵢ = rᵢ³ using the actual finite developed radii, gᵢ the local gut fraction, ḡ = Σvᵢgᵢ/Σvᵢ, wᵢ = vᵢgᵢ/Σvᵢgᵢ. Let G = (B/24) ḡ and K = 3.5G. Return exactly zero for G=0. Remove the unrelated 0.02 detrital cutoff and 10⁻⁶ capacity floor everywhere in claim generation, filtering and settlement. Preserve every live bite gate. Use built fractions for the feeding organ's area, capacity and upkeep consistently. Maintain a separate immutable root-expression record for the unchanged bite gate. Check that precomputed plans, severed tissue and unbuilt nodes cannot provide intake.

For each distinct physical donor s use normalized exposure over Δ = 8 DT. Split trajectories at crossings and patch boundaries. For a bed patch of available stock Pₛ,

```text
Eₛ = 0.44 (detritus_ratio/28) G^(2/3) Pₛ
     × Σᵢ wᵢ (1/Δ) ∫ 1[footprint i in s] W(z_bottom,i) dt
```

Use the fraction of the projected disk over each patch at each instant, with fractions summing to at most one per node. W is the existing submerged contact function. Integrate on physical motion legs, excluding coordinate remaps and collision repair jumps. For a parcel j use the existing concentration function C and relative trajectories of built tissue and the actual parcel.

```text
Eⱼ = 0.28 detritus_ratio ḡ C(mⱼ)
     × Σᵢ wᵢ (1/Δ) ∫ 1[dᵢⱼ ≤ Rᵢⱼ] (1−dᵢⱼ/(2Rᵢⱼ))
                       × min(|vᵢ−vⱼ|/0.015,12) dt
```

Rᵢⱼ is the sum of physical node and aggregate radii. No optical-span feeding sphere. Intersect each relative linear leg with the contact sphere. Integrate only inside the entry/exit roots, using the same deterministic quadrature in optimized and reference paths. Comoving advective capture is exactly zero. Moving water or a sinking parcel can give a stationary consumer a real encounter. Resolve settlement and coalescence by donor identity before debit.

One shared detrital response gives qₛ = K Eₛ/(K + ΣE). Prey damage, assimilation and failed attack costs retain their own existing settlement. Share a scarce donor proportionally by min(1, stockₛ/Σconsumers qₛ), with zero for no claims. Sum the resulting offers for d. Use a single per-consumer fractional carry, floor once, apportion integer requests among current positive contacts by largest remainder, and cap against each real donor with deterministic rotating ties. Drop denied whole claims. Carry represents digestive throughput, never an edible stock. Require a current contact for every debit. If a parcel settles into a patch, merged claims share the same physical units with grazing, repair and remineralization. No synthetic multiplier for displacement, strokes, muscle, neural activity or bite command. On a uniform bed a stationary grazer retaining the same integrated contact must be allowed to win on cost.

Code anchors are `sim-life/src/lib.rs` 2190–2275, 2913–2931, 2974–3001, 10392–10447, 22384–22441, 25338–25475, 28883–28951, 29042–29241 and 30114–30194.

### Development and inheritance

The original basal locus has negative gut, muscle and neural biases (−900, −1200, −1200). Rectification creates genuine zeros. Positive tissue channels share one 11-part simplex. Increasing a channel can dilute fixation or another component. Neural bias also affects growth drive. Heterotrophic tissue is therefore costly even before a direct maintenance charge. A muscle fraction of 0.08 and neural fraction of 0.02 cost only 120+24 µJ per update directly, versus 5,500 per added node. Neural recruitment tanh(16 neural) and muscle capacity tanh(10 muscle) are both graded. Neural presence alone does not issue a bite.

The 0.05 mutation parameter is a per-birth proposal baseline with a UV multiplier, not a per-lane mutation rate. A point perturbation changes a lane and a weaker second lane. Cis perturbations can evolve policy even on two loci. A basal duplication starts sparsely and receives new routing. Basal locus 0 carries the three relevant somatic lanes plus drive and turn cis rows. Locus 1 row zero can code bite. Derived loci route to two actions. Rollout alternatives retain the same bite command. Neither an expressed gut nor a nonzero policy row proves an open mouth.

With intralocus assortment off, a matched ancestral block comes from one parent. Gut and muscle in different copies of locus 0 cannot combine there by whole-block crossover. Mating also requires compatible, simultaneously mature local partners. Two otherwise identical three-locus genomes with distinct single duplications already incur 0.75×2/3 = 0.50 distance, exceeding 0.30. The recorded complementary opportunity mask omits gut. It cannot measure the supply of complementary predator genotypes.

**Use the existing homologous assortment option in the candidate pilot only.** Each of the eight matched ancestral weights and each intact cis row with its matching mask use a fair parent choice. Leave derived loci, incompatibility, spatial matching, clonal fallback, mutation schedule and genotype-to-tissue map intact. Test actual accepted parental pairs with a read-only shadow whole-block cross. Count creation **and destruction** of function against the same parental backgrounds before mutation. This treats free assortment within an abstract block as a hypothesis about linkage. It can break useful combinations. Do not infer that it improved long-run fitness from one combined treatment. No targeted mutation, nerve-to-gut bonus, autonomous bite command, direct policy seed, reward change or reduction in maintenance.

Code anchors are `sim-life/src/development.rs` 158–263, 271–306, 347–494, 657–707 and 1511–1529, `sim-life/src/brain.rs` 476–581 and 1589–1656, `protocol/src/lib.rs` 349–455 and 480–569, and `sim-life/src/lib.rs` 10567–10590, 14009–14012, 32802–32844, 32910–32946 and 33346.


## 4. Freeze one candidate configuration

Use the following defaults for **new candidate worlds and the candidate benchmark**. Historical snapshots retain their versioned interpretation. Withhold release promotion until the tests below pass.

| Flag | Setting | Scientific reason |
|---|---|---|
| `use_age_expenditure_senescence` | ON | OFF still kills when oxidized plus fermented exceeds 320 and does not charge dormant aging. Prevent indefinite dormancy and turnover-based size bias. Audit double charging of structural upkeep. |
| `use_stock_dependent_sediment` | ON | The available buried donor controls mobilization. The legacy route is driven by empty surface capacity and lacks the wet-only mobilization guard. Audit the coupled oxygen and buried remineralization changes. |
| `use_swept_contact_predation` | ON | Require physical contact in space and time. Preserve chronological settlement, severing remaps and execution-time funding. |
| `use_non_interpenetrating_birth` | ON | Exclude overlap-generated encounters for births and wakes. No favorable depth search for cysts. |

These choices use C3 physics as the comparison, despite C3's weak median results. They are decisions about model consistency. No arm won a replicated biological contest. Keep P1 on, P2 at 0.15, P3 on, existing optical relief on, projected optical area and F2 off, mutation baseline 0.05, detritus ratio 28. Use a fixed 4.5 photon ratio for this screen. The separate homologous-assortment option is experimental and on in this one candidate. Freeze and publish the effective configuration and build digest before running.

Route `Life::new`, `World::new`, `World::new_saturated_benchmark`, the pilot and the 200k runner through one versioned configuration. Today the four constructor defaults are false and pilot CLI booleans can override a changed constructor with false. Make overrides explicit options and assert readback. Gate 2A's `evolution` invokes a six-point calibration. If that chooses a different ratio, this pilot has not validated that configuration. Freeze calibration and reconcile the difference before certification. Never change historical expected hashes to hide a model change.

See `sim-life/src/lib.rs` 14985–15012, 28664–28724 and 32383–32475, `sim-world/src/lib.rs` 417–435, `verification/src/main.rs` 95–116, 541–603, 1145–1166 and 2021–2046, and `verification/src/bench.rs` 278–293 and 607–630.

## 5. Reject on any failed hard test

### Before the pilot

| Fixture | Required result |
|---|---|
| Three recorded cell-674 cysts in the matched local optical state | No wake, no reserved slot, no fictitious ATP. Replace the old dark-detritus test at `lib.rs:37969` with two genome-consistent tests. A dark nonconsumer stays dormant. A funded, contacting grazer with adequate flux wakes. |
| Continuous and mixed pathways | With M=54,000 and aerobic access, J=0.36 is break-even. Either representable side of the boundary must give the corresponding decision under the specified arithmetic. With no O₂ or photo supply, J=3.6 is the continuous boundary. Test first-payment failure separately. With J=0.30 photo and 0.08 chemo carbon, shared stocks abundant and O₂ sufficient, both together pass while each alone fails. Test a contribution below 0.05 and a high expression with no substrate. |
| Competition | Zero H₂S, insufficient NP/CO₂, one carbon for a two-carbon reaction, insufficient global water, shadowing, an empty local patch beside a full patch, comoving and remote POM, two cysts sharing one scarce donor, cap pressure, blocked placement. No invalid grant, no stolen slot, no change from running the preview twice. |
| Energy and escape routes | With zero uptake and B=10, n=1, A=0, M=54,000, forced active metabolism gives R=1, F=0, B'=9, final A=96,000 with oxygen. Under anoxia R=0, F=2, B'=6, final A=6,000. At B=2 no catabolism is possible. Repeat wake, failed activation, contact, feeding, division, injury and senescent expiry, including B=64 and 32 nodes before encystment. No renewed discount, unlocked reproductive mass or duplicated provenance. Preserve the six-metre settling test. |
| Passive and active controls | Equal exposure and tissue on uniform bed give equal claims. A swimmer pays for its path. A depleted patch cannot feed through a remote node. Splitting a path cannot multiply intake. Test source/destination legs, moving parcel vs comoving parcel, full depletion, competition, coalescence, settlement and regeneration. Enforce cumulative grants ≤ initial carry + ΣK, and every stock debit once. |
| Heredity and attacks | Exhaust 1,024 ancestral masks per block. Each lane and row is fair. Two independent required lanes assemble in 256 masks in an isolated complementary fixture. Identical parents are invariant. Basal motor weights and actions stay zero, no directional bias. Preserve exact bite inequalities, swept geometry and failed costs. Force the bite command to zero before capture on every step of the replay window, starting without pending contacts. No strike from that attacker. |
| Observer | Record before division and before terminal removal. Every actual parent passed the pre-transfer mass and ATP checks. Attribute fixation by reaction. Keep one birth ID per world event and separate per-parent credit. Test stroke-before-birth ordering within an episode, rejected wakes and suppressed IDs. |

**Conservation and engineering.** Audit every transaction in fixtures and every pilot tick using incremental balances independently reconciled at checkpoints. Require exact initial element totals, nonnegative pools, exact cell/global sums, patch sum = labile, bed = labile + buried, and detritus = bed + POM. Across a closed accounting boundary require Δstored_ATP + Δspent = 150000 Δrespired + 30000 Δfermented in integer units. Include flora, host costs, transfers and death sinks, and account explicitly for any external boundary term. Test zero drift even when a donor is exhausted. Include deliberate duplicate-grant, free-ATP, forgotten-debit and stale-claim failures.

Require release workspace tests and static audit clean, observer on/off equivalence, 1/4/8/16-thread hash agreement, serial/parallel and SIMD parity, save/restore across mid-window claims and partial carries, legacy fixtures via the old profile, and no unattributed deaths, forbidden strokes, clamps or nonfinite recoveries. Three clean AC benchmark repetitions must each report `passed=true`, all live, projected and measured 8-thread rates ≥400 TPS, full 4,096 free and 16,384 sessile workload, phase overrun ≤1.5 and all contract checks. A profiling peak cannot close Gate 1. Stress a separate crowded cyst bank since the saturation fixture may barely exercise wake logic.

### Five-seed decision before buying 200k

This is a deliberately strict, proposed **resource decision**. It adds no fitness logic to the simulation. Keep the frozen gate contract intact.

1. Pre-register five unused integer seeds, proposed 20261221 through 20261225 (`--start-seed 95` relative to 20261126). Verify no prior outcome screening. Use one binary and profile, from basal tick zero, no injected organisms or viruses, no reused checkpoints, tuning, replacement seeds or optional stopping. Save immutable JSON and checkpoints at 23,616, 31,808 and 40,000. These span one model day split into two half-days. Record all transitions between them.
2. **Every seed, all three snapshots.** Require canonical Tier 1, CC4 cohort mean ratio >3, positive signed real displacement and positive real-minus-shuffled gain, positive mean paired gain over the eight fixed rotations, exact flat-field null, and a live anchored organism with valid nonzero modal motion. Log the actual displacement of anchored modes as well as the record count. Report all rotations and genome-reset results. A zero motor replay must remove active motion. Require a positive rotation-mean reset gain at the endpoint before claiming an inherited response.
3. **Every seed, both half-days.** Require new paid, physically resolved predation with positive assimilated prey C and at least one predation death in each half. Track a lineage across the boundary with paid swimming preceding a birth in each half and a living, paying descendant at the end. Require the same continuity for an attacker lineage with a kill followed by reproduction and a descendant executing a kill in the second half. Report relatedness. A family-only kill chain cannot be the only evidence. Show at least one kill per half against a non-parent, non-offspring, non-sibling. These tests distinguish recurrent activity from a cumulative positive counter.
4. **Matched falsification within the pilot horizon.** At 31,808 freeze the qualifying paid swimmers by predeclared Tier-1 predicate and a paid stroke in the preceding half. Clone only for a focal-actuator-off replay ending at 40k, with background intact. Propagate suppression by the same ancestry rule, preserve all motor costs actually paid and never charge suppressed strokes. No empty cohorts. With aᵢ initially one for focal founders and zero elsewhere, inherited clonally or averaged across two parents, compare Σaᵢ over live descendants excluding founders at 40k per initial founder. Require intact minus suppressed >0 in every seed. Separately replay the first qualifying kill in each half with the attacker's bite output clamped before capture and with propulsion suppressed over the preceding 256 ticks through contact. Start both replays at the preceding L1 boundary at or before that window, preserving prior history. Require loss of the bite under command ablation and demonstrate a motor-dependent encounter in each half to claim motor assistance. Reserve the stronger term “pursuit” for approach direction lost under a matched prey-cue shuffle. Retain all negative results. Do not select replacement events after observing the replay.
5. **Any failure holds escalation.** Report the failed link even if the other four seeds are excellent. Five successes are a reproducibility screen. Even 5/5 yields a two-sided exact 95% binomial lower bound of only 0.025^(1/5) ≈ 0.478 under independent representative sampling. The matched comparison estimates the total effect of the intervention in each simulated ecosystem. It does not isolate the individual patch components.

The five-seed condition, predation and modal requirements above are extra reviewer screens. The frozen `verification/gates.toml` 69–81 and `docs/MASTER_SPEC.md` 194–198 retain the 200k canonical seed 20261126, matched zero-mutation control, trophic coexistence including >50% ingested carbon in the heterotrophic group, articulated neural variation, at least three isolated clades, disparity ≥3× initial and ≥2× control, at least two body-plan clusters, and measurable global chemical change. Report these precursors at 40k. Passing the pilot authorizes evaluation only.

