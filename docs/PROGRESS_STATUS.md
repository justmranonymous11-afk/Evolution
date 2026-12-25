# Genesis Engine v2.1 — Live Engineering & Scientific Progress Status

**Snapshot Date:** `2026-12-25` (see section 00; section 0 is `2026-12-23`, sections 1-4 date from `2026-12-17`)  
**Last GitHub Push (`origin/main` prior to this checkpoint):** `cbfe83e` (`2026-11-30 21:47:33 UTC`)  
**Frozen Gate Spec (`verification/gates.toml` BLAKE3):** `b04c382b83ccf0bbb3de93e2c1bc5d8646718d8b6de6369f88756cb0917e11fc` *(untouched)*  
**Overall Certification Status:** **IN PROGRESS (`certified: false`)** — Phase A Step 1 deep scientific remediation & performance engineering checkpoint; **not yet Gate 1–5 certified**.

---

## 00. Update 2026-12-25

This section supersedes section 0. Owner decisions are in `docs/DECISIONS.md`. No gate is newly passed: Gate 1 passed on the old physics only, Gates 2 to 5 are open.

### Done
- **Clean-up.** The slower legged-solver change is reverted. A 40,000-tick replay is byte-identical to the archived world.
- **One physics profile.** `v21-base` (production default), `v21-base-16k` and `v21-r2` are named profiles. The strain limit of 16,384 belongs to `v21-base-16k` and `v21-r2`; production stays at 4,096 until a profile is chosen. The Gate 2A swim test now uses the settings of the world it scores.
- **Long runs resume.** `run-world`, `evolution` and `replicates` continue after a hard kill with identical results. `replicates --pairs` and `merge-replicates` split the 24 eruption worlds between machines. Two gate runs cannot be mixed in one folder.
- **Speed.** Repeated work was removed (calibration cache conflicts, rest poses, spore development) with bit-identical results. Seed 20261224 reproduces the archived hashes at ticks 40,000 and 40,960. CPU gain by world: about 7x (seed 20261224, tick 40,960), 2.5x (seed 20261150, tick 40,128), 1.1x (seed 20261128, tick 200,000, older physics). Gate 1 fixture: not slower.
- **Server.** Readers no longer wait for the simulation. On a mature world the slowest `/api/health` answer fell from about 45 s to under 0.1 s. New: static hosting, QA slot (world 999), organism and cell listings, area-of-interest streaming, bounded background jobs.
- **Browser view** in `web-client/`: planet, land, sea bed and single organisms from the live stream, WebGL2, no mock data. Reviewed and corrected
  twice. The rivers and fine relief of the land are ours, not streamed; the README of the client lists all such things. Seen only in headless Chromium
  with software rendering, never on a graphics card. Known faults: the vents are
  not drawn, clouds seen from the ground have no form, a cliff that follows a cell border has a straight edge.
- **One command starts everything:** `python3 scripts/launch.py`; an evolved world for a look:
  `python3 scripts/launch.py --data run/evolved --bootstrap scratch/step1_r2_A5_matched/pilot_20261224_40000.gnsz`. Also a container. Tried on Linux only.
- **Shader check and gate matrix.** Every shader is parsed by naga and glslangValidator in the test run. The matrix lists Gates 4 and 5 and names
  missing or outdated evidence as unverified.
- **Observatory, server side:** lines of parents, causes of death, stored changes, blind watches measured by the server, specimens, notes that wait for
  the owner, a log that shows changes, and all 373 stored swim scores (25 count under today's physics, from 2 worlds; none passes). Recording costs about 0.01 % of
  the simulation time and leaves every state hash as it was. Contract: `docs/OBSERVATORY_API.md`.
- **Observatory, pages:** arrival and one uncut way down to a living body, its line of parents, watches (a person answers first, then the instrument),
  keep, the log, what changed since the last visit, the question with every stored test, and a method behind each number. A full visit on a real server
  was examined and its numbers were computed again by another way. Seen only in headless Chromium, never on a real telephone or graphics card.
- **State of the tests, 2026-12-25,** commit f633819, all parts merged: every Rust suite, 698 client tests and 36 script tests pass, 5 of 5 shader checks
  pass; the state hashes of seed 20261224 at tick 10,000 and of its 40,000-tick world 64 ticks on are unchanged. The container was not built again since
  its files changed.

### Measured, not solved
- Nine saved worlds were scored with the honest swim test. None passes Gate 2A (needs `v_ratio > 3` and `taxis_gain > 0`). Best `v_ratio` among the nine is 1.99 (seed 20261128); two worlds steer reliably (8 of 8 rotations) but swim at 0.16 and 0.04. The newest world: 0.07, 0 of 8 rotations.
- Older worlds in `scratch/ckpts_step1*` were faster (`v_ratio` 3.4 to 11.9 at 200,000 ticks) but steered away from food in the same test, and grew up with an uptake reward for own strokes that commit c000a4d removed. They are no pass.
- Energy level 4.5 remains the selected value, also with `v21-r2`.

### Open
1. First 200,000-tick world on `v21-r2` (seed 20261221, normal mutation rate): finished, `v_ratio` 0.00, nothing eaten. Eruption on a 40,000-tick world
   (seed 20261224): life falls to 63 awake bodies at tick 139,264 (mean 255 K) and is back at 2,467 at tick 302,144. Its twin without an eruption
   has 4,508 there: life comes back half way (entry 7 of `docs/EVOLUTION_ROUNDS.md`).
2. Evolution rounds for Gate 2A (at most 4 rounds or 12 days). Why swimming does not evolve, what to try and how to start: `docs/EVOLUTION_BRIEF.md`. First result (`docs/EVOLUTION_ROUNDS.md`): swimmers that already exist fade under `v21-r2`, from 2.5 % to 0.8 % of all bodies in 8,192 ticks. Four times the mutation rate brings
   hunting (313 eaten by tick 200,000 against none), but it does not last: no hunter is left at the end and `v_ratio` is 0.12 (entry 6). The living mass halves in every world, from the season, the limit of 8,192
   bodies and floating bodies that shade the bed (entry 4 there). One model year is 524,288 ticks: compare worlds only at the same tick.
3. Live bodies with 9 to 32 nodes are now solved four at a time (AVX2, same bits as the scalar solver); bodies of that size with webs, struts or
   hydro nodes still go one by one. CPU old/new, measured twice by different authors: 1.34 and 1.27 on the world with the most large bodies, 1.24
   and 1.16 on `w1_control`, 1.05 and 1.04 on `w1_seed21`, 1.02 on a young world. No newest long-run world reaches the 1.25 that was aimed at.
4. `diag-fused` fails its pinned hash because the physics changed, not only the file format. `f5ba892` switched the prepaid stroke escrow on in the v2.1 defaults. The current engine with that one switch off gives the pinned state exactly (hash `f75f866c...` in the version 12 layout); with it on `96c84245...` (version 12 layout) and `58bb01d8...` (version 15). The pin is unchanged: a new one is an owner decision.
5. Use a separate `--out` for certification runs: they rewrite files in `artifacts/`.
6. Gate 3 evidence for the gate worlds is still missing. On development worlds the recovery run and a full-length soak work with the current server (see below).

### Server and stream fixes, 2026-12-25
- **Bodies in the bed.** Bodies without live nodes were streamed with their root, not their lowest part, on the bed. 20 of the 8,192 bodies of the 40,000-tick world were drawn inside it, up to 27 mm deep; now none is. The 200,000-tick world (seed 20261128) had none before and has none now. State hashes are unchanged.
- **Direction of these bodies.** They are streamed facing the way the engine poses them, so a body keeps its direction when it gains or loses live nodes. Checked for all 9,036 such bodies of three worlds.
- **Flora.** The flora entries of the macro channel are the sway of anchored organisms, not plants of their own. They now carry the organism id and the displacement of each node (`GNS3` macro version 3, `docs/PHASE_B_ARCHITECTURE.md`). The largest sway in the 40,000-tick world is 0.04 mm.
- **Bandwidth.** One socket stays under 2 Mbit/s (macro) and 256 kbit/s (orbital). Unpaced structured frames of a mature world reached 4.9 Mbit/s. The soak now also reads full `GNS3` frames, as the browser does, in each world and counts them in both bandwidth checks: at most 233 kbit/s orbital and 531 kbit/s macro in three development worlds.
- **Recovery script.** Passes: SIGKILL with a pending plate job and an identical replay, quarantine of a panicking world, historical forks, custom worlds, ancestor assay. The kill was made in a development world with one organism. Quarantine, forks and custom worlds were run on worlds with 195 and 1,183 organisms, not on a full one. The script's own request for a world with invalid time scales was incomplete and never reached the server's check; corrected.
- **Memory.** The server gave free memory back to the system every 8,192 ticks. Its size then fell by 15 to 20% for a few seconds, until the next copy of a world needed the memory again; this failed `rss_band`. It now does so only near its memory limit.
- **Viral microscopy check.** It passed without any fluorescence. It now images an infected host with the antibody of its strongest strain (the inverted epitope, because antibodies bind the complement) and with a mismatched one, and needs more light from the first. Earlier passes of this check are not evidence.
- **Soak, one to a few organisms, full length** (100,928 ticks or more in each of three worlds, 560 s): 17 of 18 checks pass. `rss_band` is 5.6% (allowed 10%; 16.2% before the memory fix), `rss_slope` 0.46% per minute (allowed 0.5%) and levelling off. The microscopy check fails: at the start it is selective (15 against 2e-86), at the end the virus has died out and no host is infected.
- **Soak, 200,000-tick world of seed 20261128, 540 s on a busy machine** (312 ticks in each of three worlds): 13 of 18 checks pass, microscopy included (6.0 against 5e-31). Peak memory 1.44 GB of 3.5 GB. `live_ticks`, `disk_slowmo_replay` and `globe_history` need more ticks than such a short run has. `rss_slope` (1.45% per minute) and `rss_band` (13.4%) fail because memory grows by about a fifth in the first 150 to 200 ticks after loading. In one world run alone for 160 ticks, allocated memory rose from 113 to 197 MB: about 27 MB lookup tables of the process, 40 MB caches of the organisms, the rest mainly population growth. The band counts every sample after 30 s, so a long run passes it only if these ticks are over by then and the population stays steady.
- **Full soak on that world:** 0.34 CPU seconds per tick for all three worlds together, so 100,000 ticks need about 9.6 CPU hours. At 0.6 to 0.8 ticks/s on the busy machine that is 37 to 48 hours; the script gives up after 48.

---

## 0. Update 2026-12-23: progress and remaining work

This section supersedes the dates, push status and next steps below. Sections 1-4 are the 2026-12-17 snapshot. Figures here come from commit messages, saved benchmark files and the Antigravity session log; no tests or benchmarks were re-run for this update.

### Done since the 2026-12-17 snapshot
- `321e134`: Meta-Audit #15 conservation and modal compatibility fixes. Reported: 518 passed / 0 failed / 3 ignored, median 409.352 TPS.
- `2ef928c` (Wave 2B2): funded target slew, prepaid escrow, hinge history, strict R2B closure. Reported: 551 passed / 0 failed / 3 ignored, 402.44 TPS clean AC control, Seed-24 40k pilot with 0 elemental drift and 0 work violations.
- `8f55c72` (R2B performance Wave 1): canonical Gate 1 `saturation-bench` 415.26 TPS.
- GitHub push restored: the earlier HTTP 403 is resolved and `cbfe83e..8f55c72` was pushed on 2026-12-23.

### Open: R2B performance gate (`saturation-bench-r2b`, cooled)
Targets: `>= 400 TPS` and `xpbd_core_ms <= 10.12`.

| Run | 8-thread TPS | XPBD ms | Result |
|---|---|---|---|
| Wave 1 (`r3d1_cool`, committed in `8f55c72`) | 351.6 | 11.10 | below target |
| Wave 2 (`r3d2_cool`, `legged_oct_avx2.rs`) | 338.4 | 11.78 | **regression** |

Wave 2 is committed as work in progress so it is not lost. It built with 0 warnings, passed the static audit, 30/30 targeted `sim-life` tests and the `ab-slew` hash check; the full workspace suite was not run on it. **Revert it unless a new measurement shows a gain.**

### Remaining work, in order
1. Revert the Wave 2 solver change, then decide how much more to spend on R2B speed. Meta-Audit #27 advised at most 1-2 further focused rounds.
2. Batch 2B-3 Seed-24 biology. The Astra 6.3 review names joint developmental expression, steering availability, sustainable propulsion and feeding eligibility; viral saturation should be removed as a confounder.
3. Close Step 1: 5-seed confirmation on the untouched seeds `20261226..=20261230`, then re-check Gate 1.
4. Gates 2 and 3: both `not_passed` in `verification/report/subsystems.json` (`certified: false`).
5. Gate 4: Phase B `web-client/` (not started).
6. Gate 5: packaging and `--scale-tier high` (not started).

### Not in this repository
- 84 files under `scratch/` could not be read (access denied) and are not committed.
- Antigravity's own working folder for this session (benchmark outputs and review notes outside the repository) remains only on the local machine.

---

## 1. Five-Gate Status Overview (Zero Thresholds Relaxed)

| Gate / Phase | Status | Current Ground Truth |
|---|---|---|
| **Static Audit (`scripts/static_audit.py`)** | **PASS (`0` findings)** | `ok: true`, `finding_count: 0` across `protocol`, `sim-world`, `sim-geo`, `sim-life`, `sim-patho` (`artifacts/static_audit.json`). |
| **8-Invariant `i128` Atomic Conservation** | **PASS (`0` drift)** | Exact `0` integer drift verified across all 8 atomic invariants, `WaterLedger`, and First/Second Law ATP closure in every unit, factorial, and continuation run. |
| **Cross-ISA 0-ULP & 0-FMA Determinism** | **PASS (verified on pinned baselines)** | Bit-exact 1T == 8T Blake3 hashes (`step0-check`), zero FMA instructions in AVX2/SSE2 kernels (`dumpbin`), bit-exact `v6–v9` legacy replay. |
| **Gate 1 — Saturation `>= 400 TPS` (8T, 3/3 clean AC)** | **PASS (`36/36`)** | **36/36 Gate 1 checks passed (`verification/report/subsystems.json`); `408.18 TPS` 7-run median** (`6/7` clean AC passes in `ac_final_n7_clean`, `wall_1core=13.29 ms`, `overrun=1.246`), **`Sol 6.2 xhigh` APPROVED**, local commit `7c0d4f9` (`505 passed / 0 failed / 3 ignored`, GNS2+GNS3 verified; `git push` skipped due to HTTP 403). |
| **Step 1 / Gate 2A — De Novo Evolutionary Emergence** | **OPEN (active R0–R3 remediation)** | Zero-bias de novo motility, multicellularity, and viral coevolution observed across seeds (`basal_all_zero = true`, `mirror_bias_max = 0.0`, `zero_drift = true`). The `7c0d4f9` 5-seed 40k pilot (`20261221..=20261225`) finished `0/5` passing on joint taxis/predation/modal criteria (`gpt-6.3-astra xhigh` + Carbon adversarial reviews); now executing pure-physics R0–R3 remediation keeping confirmation seeds `20261226..=20261230` untouched. |
| **Gate 2 (2A–2D) & Gate 3 — Full Phase A Re-Certification** | **QUEUED** | Pending Step 1 closure & Gate 1 `>= 400 TPS` sign-off (`canonical.sqlite`, all 7 `artifacts/qa_checkpoints/*.gnsz`, 12 paired LIP replicates, `soak.json` RSS-step prewarm fix, `verification/report/subsystems.json` 78/78 green). |
| **Phase B / Gate 4 — AAA WebGPU/WebGL2 `web-client/` & 12-View PNG QA** | **NOT STARTED** | Architecture frozen in `docs/PHASE_B_ARCHITECTURE.md`; strictly gated on Phase A completion (zero mock data). Will include offline `naga` WGSL/GLSL CI and direct visual inspection of all twelve `1600x900` Playwright PNGs with Astra 6.3. |
| **Gate 5 — Reproducible Packaging & `--scale-tier high`** | **NOT STARTED** | `Dockerfile`, `docker-compose.yml`, `scripts/launch.py`, `ARCHITECTURE.md`, and 64 GB `--scale-tier high` live verification queued after Gate 4. |

---

## 2. Major Engineering & Scientific Milestones Since `cbfe83e` (`7c0d4f9` Gate 1 Certified)

### A. 0-ULP / 0-FMA AVX2 & SSE2 Performance Engineering (`b3dbcb4` → `5f20534`)
- Implemented bit-exact **0-ULP, zero-FMA AVX2 (`F64x4`) and SSE2 (`F64x2`)** kernels for pelagic, webbed (`proto3_simd.rs`), and legged (`quad_avx2.rs`) XPBD solvers, compound-eye photometry (`senses.rs`), and CTRNN/predictive-coding brain inference (`brain.rs`).
- Added fused epoch stepping, exact Lie–Trotter drag, P0 `sim-patho` host/field scalability optimizations, and `Organism` cold-field relocation restoring the `<= 1,448 B` hot-struct stride (recovering 224 KiB across 4,096 active slots).
- Added parallel `.par_chunks(4)` swept-predation narrow phase and P1 pre-mechanics position capture to address the `+0.706 ms/tick` serial swept-capture overhead diagnosed by Sol 6.2.

### B. Pure-Physics Ecological & Biophysical Realism (`d2b9562` → Stage-C1.5)
- **Zero-bias / Zero-cheat actuation & optics (`85902ed`, `c000a4d`, `5019664`, `f275d7b`):** Enforced quadratic `FundedActuation` drive+turn ATP budgeting, motor-invariant fluid slip, pre-credit equal-area detritus fallout, 3D host-origin viral rupture deposition, Galilean bite closing speed, and elimination of `sh_transport` micro-twitch cliffs and `active_speed_ms` canopy relief.
- **Contact mechanics & holdfasts (`02a256c`, `32909bd`):** Locked Hertz/Winkler contact & wet adhesion latching (`v8` wire format) with exact round-to-nearest-even and conservation rollback.
- **Waterline, canopy, and benthic mechanisms (`P1`, `P2`, `P3`, `F1a/F1b`, `F2`):** Implemented continuous wetted-volume waterline Visser mixing (`P1`), photon-conserving 4-quadrant bilinear canopy optics (`P2`, with exact 0-ULP legacy arithmetic on `p2_eps == 0.0` and pre-turnover L1 `surface_bin0_photon_share` telemetry), mass-action benthic detritus encounter preserving the Holling ceiling (`P3`), exact Green's-theorem 2D projected disk-union cross-sections (`F1b`), and local Beer–Lambert slab-mean same-layer PAR (`F2`).
- **Stage-A/B & Stage-C1.5 physical remediations (behind explicit flags, defaults preserved until promoted):**
  - **Continuous swept sphere-sphere predation (`use_swept_contact_predation`):** Replaced static `+45 mm` air-gap lunge with continuous swept CCD across both source and destination crossing legs, chronological global settlement, execution-time revalidation of attacker biomass/ATP/senescence, and post-severing node remapping for both attacker and prey. In controlled `Forensics2x2` replays (`64.6k → 72.8k`), biological-parent kills dropped **94%** (`405 → 24`) and air-gap bites dropped from `61.4% → 9.4%`.
  - **Non-interpenetrating birth placement (`use_non_interpenetrating_birth`):** Places newborns strictly outside all living neighbors (`>= 5 mm` clearance, including emergent `land = None` terrestrial organisms), reducing birth interpenetrations from `8,621 → 0` and `< 5 mm` spawns from `13,392 → 0`.
  - **Mass/maintenance-normalized senescence clock (`use_age_expenditure_senescence`):** Diagnosed that the legacy fixed whole-body `oxidized + fermented > 320` cap imposed a **59× higher senescence hazard on 6+-node bodies** and penalized active swimming (`E_no_act > D`). Implemented an exact integer monotonic damage accumulator with post-development/regeneration enforcement, reproductive exclusion, and unified active aging on land (eliminating the legacy `1/36` `LandState` aging discrepancy via a separate endurance fixture).
  - **Stock-dependent benthic sediment kinetics:** Added wet-only mobilization guard and unconditional `floor_with_carry` fractional recurrence before oxygen/availability limits to address multi-million-μmol seabed detritus lockup.
  - **Strict telemetry & mutation accounting:** Split strict Stage-4 organisms/events cleanly from broader paid-stroke counters, added `mutate_detailed` separating realized mutations from boundary fallbacks, and pinned 13 non-circular literal BLAKE3 golden mutation vectors (`development.rs`).

### C. Checkpoint Wire Compatibility & Benchmark Infrastructure
- **GNSC wire evolution (`v3/v4 → v6/v7 → v8 → v9 → v11`):** Explicit versioned backward-compatible deserialization (`world-server/src/history.rs`), rejecting experimental colliding `v10` headers, pinning real archived `v9` fixtures (`real_v9_fcd29af.gnsz`), and preserving saved treatment flags via `Option<bool>` CLI overrides (`ContinuePilot`).
- **Fail-closed AC/Defender/Clock benchmark runner (`scripts/bench_ac.py`):** Added Win32 `ACLineStatus`, Defender (`MsMpEng`) pre-warm and dual settled POST PDH windows, concurrent `GetSystemTimes` background-CPU (`BgCPU`) accounting, in-run `% Processor Performance` sampling, isolated outputs, unique contended archives, and hardened JSON payload validation.

---

## 3. Adversarial Multi-Model Review Discipline

Every major physics, biology, and systems decision is audited under a reject-by-default protocol:
- **Biology, Evolution, Statistics & Future Phase B Visual QA:** **Astra 6.3** (`gpt-6.3-astra`, `max`/`xhigh` via Codex CLI) + **Carbon / Neon** reviewers. Astra 6.3 (`xhigh`) initially caught 6 release-build P0 defects across Stage-C and verified their closure under the dual-reviewer A* audit alongside **Sol 6.2** (`gpt-6.2-sol`, `xhigh`). Following `7c0d4f9` Gate 1 certification (**36/36 passed**, **408.18 TPS** median, **505 passed / 0 failed / 3 ignored**, `step0-check` bit-exact `ckpt_512t=25c46c09...`, `sat_64t=b344b6b3...`, `sat_cand_64t=f75f866c...`), both **Astra 6.3 (`xhigh`)** and **Carbon** audited the `20261221..=20261225` 5-seed 40k pilot (`0/5` passing) and prescribed staged pure-physics R0–R3 remediations.
- **Systems, Rust & AVX2/SSE2 SIMD Performance:** **Sol 6.2** (`gpt-6.2-sol`, `xhigh`/`high`) + **Neon/Carbon** auditors.
- **Continuous 4-Hour Independent Meta-Audit:** Tracks work ethic, zero relapses to `gpt-6.2-astra`, anti-laziness citation rigor, commit hygiene, and strict adherence to all 5 frozen Gates.

---

## 4. Immediate Next Execution Sequence (Uncompromised Critical Path)

1. **Gate 1 Certification (`7c0d4f9`) — DONE:** Verified `static_audit.py` (`0` findings), `audit_disasm.py` (`0` FMA, `0` non-BLAKE3 ZMM), `cargo test --release --workspace -- --test-threads=1` (**505 passed / 0 failed / 3 ignored**), `node protocol/golden_vectors/verify.ts` (GNS2 + GNS3 byte-identical), `mechanisms`/`ablations`/`mutations` (`46/46`)/`deep` (`20,000` model years), `N = 7` consecutive clean AC series in `ac_final_n7_clean` (`6/7` passes, **408.18 TPS** median archived to `artifacts/performance.json`), `.venv\Scripts\python.exe scripts\assess.py` (**Gate 1: 36/36 passed**), **`Sol 6.2 xhigh` APPROVED**, committed locally as `7c0d4f9` (`git push` skipped due to HTTP 403).
2. **Stage A+B (R0/R1) & Adversarial R2 Remediation Plan — DONE:** Executed Stage A (R0 zero-dynamics instrumentation + `diag-swim`) and Stage B (R1 unified-feeding interoception + conserved prepaid stroke escrow + `GNSC v13`; 504/504 tests passed, 0 static-audit/disasm findings, `step0-check` legacy v9 hashes bit-exact, Seed-24 R1 probes ON/OFF completed), reviewed with Astra 6.3 (`max`) + Carbon -> now executing Stage R2A isolated pure-physics remediation keeping confirmation seeds `20261226..=20261230` untouched.
3. **Close Step 1 Biology (R2–R3 & 5-seed confirmation):** Complete R2A/R2B causal ablations + Astra 6.3/Carbon sign-off -> untouched 5-seed confirmation (`20261226..=2030`) + Gate 1 `>= 400 TPS` re-check.
4. **Execute Phase A Steps 2–3 (Gates 1–3 Certification):** Full Gate 1 suite (mechanisms, ablations, 46/46 mutations, deep time), Gate 2 (`200k` canonical + control + `60k` viral + `262k` Impact/LIP + 12 paired LIP replicates + all 7 `artifacts/qa_checkpoints/*.gnsz` + `canonical.sqlite`), Gate 3 (SIGKILL mid-L5 recovery, 100k-tick/5-min multi-client soak with prewarmed 3-world L3+L4), and `verification/report/subsystems.json` (`78/78` green, `phase_a_certified: true`; `certified` needs all five gates).
5. **Execute Phase B (Gate 4 — AAA WebGPU/WebGL2 `web-client/`):** Build `web-client/` strictly against live Phase A server & checkpoints, pass offline `naga` WGSL/GLSL shader CI, capture all twelve `1600×900` Playwright render-truth views, and visually inspect every PNG directly with Astra 6.3 + Carbon until AAA scientific-cinema quality is met.
6. **Execute Gate 5 Packaging & `--scale-tier high` Showcase:** Ship live-tested `Dockerfile`, `docker-compose.yml`, `scripts/launch.py`, `ARCHITECTURE.md`, and final all-green 5-gate `subsystems.json`, then push final certified release to `origin/main`.
