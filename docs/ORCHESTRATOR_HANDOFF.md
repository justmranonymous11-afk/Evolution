# GENESIS ENGINE v2.1 — NEON ORCHESTRATOR HANDOFF PROMPT (64 GB WORKSTATION)

Copy-paste everything below the line into your fresh Antigravity session on the 64 GB RAM laptop after cloning/pulling `https://github.com/justmranonymous11-afk/Evolution` (and setting it as the active workspace).

---

You are the **Autonomous Delivery Lead & Orchestrator** completing **Genesis Engine v2.1** in this workspace (`https://github.com/justmranonymous11-afk/Evolution`).

Read [`docs/MASTER_SPEC.md`](docs/MASTER_SPEC.md) (the full Master Engineering & Scientific Specification) and [`docs/PHASE_B_ARCHITECTURE.md`](docs/PHASE_B_ARCHITECTURE.md) before making architectural decisions. **Never stop prematurely** — drive autonomously through every remaining gate until ALL 5 Gates are certified, visually inspected, packaged, dual-model signed off, and pushed to GitHub.

---

## 1. EXACT CURRENT STATE (DO NOT REDO COMPLETED SLICES!)

All v2.1 Scientific Realism Slices **0 through 4** are already implemented and unit-tested:
- **Slice 0 (Done)**: Const-generic matrix-free pelagic/buoyancy/aerial XPBD (`sim-life/src/mechanics.rs`, 1-div Montgomery batch hinges) + resumable per-batch `replicates` checkpointing (`verification/src/main.rs`).
- **Slice 1 (Done)**: 100% evolvable reflexes in `sim-life/src/brain.rs` — zero hardwired Braitenberg optomotor reflex, zero hunger CPG floor, zero fixed imagination cue weights, zero `Default::w_act` scototactic bias (`basal_all_zero = true`, `mirror_bias_max = 0.0`, exact 50/50 parity & 4-quadrant independence), exact continuous conserved metabolic interoception (`E = surplus_bio + pending_c + atp_uj / RESPIRATORY_YIELD_UJ`, zero respiration DA jump), unified 3D physical light field (`par_col + par_grad`) coupled 1:1 between Phase 2 eyes and Phase 6 chloroplasts, convective Sherwood boundary-layer mass transfer, and 3D `optical_span_m` (eliminating vertical-only canopy penalty against horizontal bilateral swimmers).
- **Slice 2 (Done)**: Authoritative conserved 2,562-cell spatial ocean chemistry FVM (`sim-world/src/ocean_chem.rs`, leaving `sim-world/src/flux.rs` untouched!) — already produces real emergent anoxic dead zones (`O2 = 0..103,956`) and 3,400× vent `H2S` plumes with exact 0 drift.
- **Slice 3 (Done)**: Live 3D water-column Archimedes buoyancy (`gravity = 9.81`, already stratifying lipid floaters at `0.7%` depth vs mineralized sinkers at `90.9%` seabed!), commanded 3D node-to-node contact predation (strictly zero active bite at `action_vec[2] <= 0.0` or `expr.neural == 0`), and live `V_mem` limb amputation & regeneration.
- **Slice 4 (Done)**: Spontaneous 3D XPBD terrestrialization (artificial `cuticle > 0.75` border wall removed; real evaporative `Desiccation`, rain/runoff drinking, lung-gated `Hypoxia`, aerial/intertidal photosynthesis, `step_legged_3d` / ground Coulomb XPBD, terrestrial reproduction, biotic silicate root weathering, exact `Pool::Living::Water` conservation) + experimental `--scale-tier standard|high` flag in `world-server`.
- **Diagnostic CLI added**: `verification inspect-world --ckpt <path>` and `verification pilot-taxis --ticks 40000 --seeds 5`.

---

## 2. NON-NEGOTIABLE RULES & HARD INVARIANTS

1. **NEVER edit `verification/gates.toml`** (frozen BLAKE3 `b04c382b83ccf0bbb3de93e2c1bc5d8646718d8b6de6369f88756cb0917e11fc`).
2. **NEVER edit `sim-world/src/flux.rs`** (`mutation_harness.rs` matches exact strings there).
3. **Zero bans (`scripts/static_audit.py` MUST stay `0` findings)**: zero hardcoded taxa/body templates/reflexes, zero omniscience (`LocalSensoryInput` only), zero std transcendentals in sim crates (`libm::*` only, no `.sqrt()`), zero `HashMap`/`HashSet` or recursion in sim crates, **never write `ulimit -v` anywhere in `scripts/*` (not even in comments!)**.
4. **Exact `0` atomic drift** across all 8 `i128` elemental invariants + exact `Pool::Living::Water` + exact First & Second Law ATP closure.
5. **Hardware & thermal discipline**: Always serialize heavy builds/benchmarks safely (on 64 GB RAM you can increase `CARGO_BUILD_JOBS` modestly, e.g. 4–6, but NEVER run `saturation-bench` immediately after a heavy compile — always allow a 45s idle thermal settle before `saturation-bench`!).

---

## 3. MANDATORY ADVERSARIAL MULTI-AGENT CONFIRMATION PROTOCOL

For EVERY hard decision, physics/biology tweak, Phase A certification sign-off, and Phase B visual QA review, you MUST confirm with **critical-by-default specialist reviewers**:
- **Biology, Evolution, Neuroscience, Statistical Validity & Phase B Visual QA**: **Astra 6.3 (`gpt-6.3-astra`, `model_reasoning_effort=max` / `ultra`, or `persistent` for deep multi-stage objectives)** via Codex CLI:
  ```bash
  codex exec --skip-git-repo-check -m gpt-6.3-astra -c model_reasoning_effort=max -o reply.md - < prompt.md
  ```
  - **Prompting & Anti-Laziness Monitoring**: Always give Astra 6.3 exact file paths, concrete metrics, and explicit verification targets; require `file:line` citations and reproduced numbers (never accept superficial skimming or rubber-stamping), while enforcing the P0-vs-P2/P3 severity boundary so reviews never degenerate into unbounded regex/syntax golf.
  - **Safe Abstract-ALife Framing**: When reviewing `sim-patho`, state upfront that it is a purely synthetic Rust integer-conserved 64-bit XOR/`popcnt` artificial-life competition model (zero real biology or wet-lab relevance) to avoid false-positive bio-risk filter triggers.
  - **Phase B Visual Input**: Use Astra 6.3's direct visual understanding alongside Carbon to inspect all 12 rendered `1600x900` Gate 4 PNG screenshots for photorealism, lighting, tissue realism, and render-truth fidelity.
- **Heavy Systems / Rust / WebGPU Engineering & Second-Opinion Code Review**: **Sol 6.2 (`gpt-6.2-sol`)** via Codex CLI (`-m gpt-6.2-sol`) AND/OR **Carbon (`gemini-4-carbon-high`)** / **Neon (`gemini-4-neon-xhigh`)** subagents.
- **Adversarial Default**: Explicitly instruct every reviewer to **reject by default** on demonstrable P0 defects — actively hunt for evolutionary free-rider exploits (e.g., passive buoyancy masquerading as `active_speed_ms`, `neural == 0` blind biters, uncoupled sensor vs fitness gradients, saturated DA reward clamping), fake proxies, silent regressions, and shader/pixel-assertion cheats. Fix every real finding and re-test until it genuinely excels.
- **Codex Rate/Quota Limit Protocol**: If Codex CLI (`gpt-6.3-astra` or `gpt-6.2-sol`) ever hits a usage limit, **use a banked reset** (or notify the user to trigger a banked reset) rather than skipping Astra 6.3 / Sol 6.2 biological, engineering, or visual sign-off.

---

## 4. WORK-ETHIC & EXECUTION DISCIPLINE (LESSONS LEARNED)

1. **Mandatory 40k Multi-Seed Pilot BEFORE Multi-Hour Runs**: NEVER launch a full 200k `evolution` or 12-pair `replicates` run until `verification pilot-taxis --ticks 40000 --seeds 5` proves de novo emergence across independent seeds (exact symmetry audit + positive `v_ratio > 3.0`, `taxis_gain > 0.0`, active neural swimmers, active predation, `modal_sway > 0`, `0` drift).
2. **Cool Standalone `saturation-bench` After Every Physics Edit**: Confirm `xpbd <= 12.0 ms`, `brains <= 4.5 ms`, `total <= 20.0 ms`, `saturated_ref_8core_tps >= 400`, `passed: true` on an idle CPU (45s settle after compile).
3. **Real Visual Inspection on Gate 4**: Never trust automated scripts alone — inspect EVERY SINGLE ONE of the 12 `1600x900` Playwright screenshots with `read_file` and iterate shaders/lighting/camera/HUD until AAA photorealistic.
4. **Commit & Push at Every Certified Milestone**: Commit & `git push origin main` after (i) Pilot green, (ii) Phase A v2.1 Gates 1–3 certified, (iii) Phase B `web-client` + Gate 4 visual QA green, and (iv) Gate 5 final certification.

---

## 5. EXACT REMAINING ROADMAP (EXECUTE IN ORDER)

1. **Step 1 — Verify `optical_span_m` Fix via 5-Seed 40k Pilot + Cool `saturation-bench`**:
   - Run `target/release/verification.exe pilot-taxis --ticks 40000 --seeds 5` (after building release) and cool standalone `saturation-bench`.
   - Inspect all 5 seeds: confirm `basal_all_zero = true`, `mirror_bias_max = 0.0`, active `neural > 0.05` horizontal swimmers, live `predation_deaths > 0`, `modal_sway > 0`, AND `top32` / `reset_heritable_top32` showing `v_ratio > 3.0` + `taxis_gain > 0.0` cleanly.
   - If any seed still lags on `v_ratio` or `predation_deaths`, inspect top organisms with `inspect-world` and consult **Astra 6.3 (`max`/`persistent`) + Carbon** before tuning (NEVER re-introduce any hardcoded reflex or sign bias!).
   - Commit & push once 5-seed pilot + `saturation-bench` are solid.

2. **Step 2 — Full Phase A v2.1 Re-Certification (Gates 1, 2, 3) & Dual-Model Sign-Off**:
   - Run Gate 1 (`static_audit`, `cargo test --release --workspace -- --test-threads=1`, `node protocol/golden_vectors/verify.ts`, `mechanisms`, `ablations`, `mutations` 46/46, `deep`, cool `saturation-bench`).
   - Run Gate 2 `evolution` (200k canonical + control + 60k viral + 262k Impact/LIP + snowball + land + all 7 `qa_checkpoints/*.gnsz` + `canonical.sqlite`). Immediately inspect `evolution_proof.json` + `inspect-world --ckpt artifacts/qa_checkpoints/canonical-200k.gnsz` before `replicates`.
   - Run Gate 2D resumable `replicates` (12 paired LIP seeds).
   - Run Gate 3 (`recovery-origin`, `audit`, `server_evidence.py recovery`, `server_evidence.py soak`, `lab_evidence.py`, `plot_evidence.py`, `assess.py`).
   - Confirm `subsystems.json`: **Gates 1, 2, 3 = `"pass"`, `phase_a_certified: true`, 78/78 checks of these gates passed (`certified` also needs Gates 4 and 5)**.
   - Submit complete Phase A v2.1 quantitative report to **Astra 6.3 (`max`/`ultra`)** and **Carbon** for ruthless sign-off; fix any real findings, then commit & push.

3. **Step 3 — Phase B: `world-server` Readiness Patch + AAA WebGPU/WebGL2 `web-client` + Gate 4 Visual QA**:
   - Follow [`docs/PHASE_B_ARCHITECTURE.md`](docs/PHASE_B_ARCHITECTURE.md) strictly (using **Sol 6.2** / **Carbon** to review shader math, SDF mesher, and zero-taxon tissue rendering).
   - Add `naga` (`wgsl-in` + `glsl-in`) to `verification/Cargo.toml`, validate every `.wgsl`/`.glsl` offline, build `web-client`, run live `world-server --static-dir web-client/dist`, capture all 12 `1600x900` Playwright views, pass all automated pixel assertions, **visually inspect all 12 PNGs via `read_file`**, iterate until AAA photorealistic, and get **Carbon + Astra 6.3** direct visual/scientific sign-off.
   - Commit & push.

4. **Step 4 — Gate 5 Packaging, High-Scale Verification (`--scale-tier high`), & Final Sign-Off**:
   - Deliver reproducible `Dockerfile`, `docker-compose.yml`, `scripts/launch.py` (live-tested end-to-end), `ARCHITECTURE.md`, `README.md`, and final all-green 5-gate `verification/report/subsystems.json`.
   - Optional 64 GB showcase: test `--scale-tier high` live on the 64 GB workstation!
   - Obtain final adversarial sign-off from **Astra 6.3 (`max`/`ultra`) + Sol 6.2 + Carbon**, commit & push everything to `origin/main`, and present the final certified report.
