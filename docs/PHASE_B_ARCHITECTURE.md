# Genesis Engine v2.1 — Phase B Architecture & Gate 4/5 Blueprint

Distilled from the pre-implementation architectural audit (`carbon-arch`, `gemini-4-carbon-high`) and verified against the live Rust wire protocol (`protocol/src/wire.rs`, `sim-life/src/lib.rs`, `world-server/src/main.rs`).

---

## 1. Required `world-server` Readiness Patch (Before `web-client` Dev)
Keep all existing Gate 3 endpoints 100% compatible and re-verify `server_evidence.py recovery` after patching:

1. **Single-Port Static Asset Hosting (`--static-dir`)**:
   - Add `--static-dir <path>` CLI flag (optional; serves `web-client/dist` via Axum 0.8 `.fallback(get(serve_static))`).
   - Canonicalize path (`fs::canonicalize`) with strict prefix check against `static_dir` (prevent path traversal).
   - SPA fallback to `index.html` ONLY on non-`/api/` and non-`/ws` extensionless paths.
   - Explicit MIME headers: `.js`/`.mjs` → `text/javascript; charset=utf-8`, `.wasm` → `application/wasm`, `.css` → `text/css; charset=utf-8`.
2. **Bounded Replaceable QA Checkpoint Slot (`world = 999`)**:
   - Do **NOT** load Views 7–11 via `/api/forks` (`ids.len() < 4` is Gate-3 tested) or step `bolide-impact.gnsz` at 512 TPS (it would blow past the active crater/plume before capture).
   - Add `qa_world: RwLock<Option<(String, bool /*paused*/, SharedWorld)>>` activated by `POST /api/qa/activate/{name}` (`{"paused": true}` default, optional `{"step_ticks": k}`), validated via `checkpoints::load(&s.dir, &entry)`.
   - Route `/ws?world=999`, `/api/globe/999/...`, `/api/site/999/...`, `/api/drill/999/...`, `/api/organism/999/...`, `/api/microscopy/confocal`, `/api/lab/imagination`, `/api/lab/causal` through a shared `get_world_or_qa(world_id)` helper.
3. **`GET /api/organisms/{world}` Endpoint**:
   - Returns real live `(id, cell, nodes, viral_load, strain_epitopes)` from `w.life.organisms` + `w.patho.hosts` (needed for View 11 multi-host confocal microscopy Spearman `rho >= 0.9` across 5 real infected hosts when `world = 999` is unpacked from `viral-2c.gnsz`).
4. **AOI Streaming Parameter on `/ws` (`aoi_cell: Option<u16>`)**:
   - `macro_packet` slices `organisms.skip(start).take(512)` on `(cell, id)`-sorted organisms. With `~5,000` organisms, `start=0` only covers cells `0..~280`.
   - Compute `start = w.life.organisms.partition_point(|o| o.cell < aoi).saturating_sub(count / 4)` so zooming into any reef/vent/shore cell `0..2561` streams local organisms in real time.

**As built (2026-12-24)**

- **Readers never wait for a tick.** One simulation thread owns every world. After each commit it may publish an immutable, `(cell, id)`-sorted copy (`world-server/src/views.rs`); every endpoint and socket reads the newest copy through `App::view(world)`. A lock released between ticks was rejected: one tick of a mature world takes up to seconds on a busy machine, `std::sync::Mutex` is not fair, and readers would slow the simulation. Reading the database instead was rejected because full snapshots exist only every 8,192 ticks.
- **What it costs.** Copies are limited to about 10% of the run time while someone reads and 1% otherwise, so a view can be a few ticks old. It is always a committed state, plus any field probe applied since (history does not record probes, as before). Memory grows by about one extra copy per world.
- **Measured** with `scripts/reader_latency.py` on the 40,000-tick development world (8,192 organisms) on 4 shared cores at a load average of 9 to 12. Before: readers waited for a whole 64-tick batch, about 40 to 45 s in one run and up to 161 s in another, and open sockets got a new state every 64 ticks. After: every request and first frame took at most 0.1 s (p95 at most 0.05 s), and open sockets got a new state about every 2 ticks. `/api/lab/causal` and `/api/phylogeny` count clades, which takes 1 to 2 s of computing once per published copy, so clients should not poll them faster than every few seconds.
- **Batches.** A batch still commits atomically before anyone sees it, but it now holds 1 to 64 ticks, aiming at 125 ms, so the committed head follows a slow world closely. World state does not depend on the batch size. No batch crosses a multiple of 64, so snapshots (every 8,192 ticks) and globe frames (every 2,048) are stored at exactly those ticks whatever the machine load.
- **Work that holds whole worlds** (`world-server/src/jobs.rs`) runs one of each kind at a time: history replays (`/api/history`, `/api/globe`, `/api/site`, `/api/drill`), ancestry assays, QA activations and checkpoint downloads. The turn belongs to the working thread, not to the request, because a disconnected client ends the request but not the thread. When the client leaves, queued work never starts and running work stops before its next tick, so a browser may abort stale history reads freely. Assays have their own turn because one can run for hours on a mature world and history reads should not wait for it. A QA activation that overlaps another one answers 409. Measured with four copies of the 40,000-tick development world plus a replay, an assay and repeated QA activations at once: at most 2,658 MB, against the 3,303 MB at which the watchdog of the default budget stops the server.
- **Fatal errors** are printed when they happen. The process then waits at most 5 s for open requests and 3 s for background work before it exits.
- **QA world 999.** `POST /api/qa/activate/{name}` takes `{"paused": true, "step_ticks": k}` with `k <= 8192`. The slot is always paused (`"paused": false` is refused), holds exactly one tick, is listed under `qa` in `/api/health` and not under `worlds`, and does not count towards the fork limit. Open sockets on world 999 get the new state, with its metadata block, when the slot is replaced.
- **`GET /api/organisms/{world}?cell=&offset=&limit=`** also returns position, biomass and generation; at most 1,024 rows per page. Epitopes are decimal strings because browsers round numbers above 2^53; the confocal endpoint accepts the same strings for `probe_a` and `probe_b`.
- **`aoi_cell`** needs `channel=2&format=gns3`. The lead of a quarter frame is taken from `min(count, 512)`, the most a frame can hold; with `count=2562` the plain formula would end before the requested cell. `start` then counts from there.
- **`GET /api/cells/{world}`** returns the number of organisms and plants in each of the 2,562 cells.
- **Bodies on the wire.** An organism with muscle has live node positions and streams those. One with almost none (`muscle <= 0.02`, 7,427 of the 8,192 bodies of the 40,000-tick development world) has none, so the server streams its rest pose: root at its `position` in plan, lowest point one root radius under it. A body on the bed therefore stands on the bed; before, a part that hangs below the root was drawn inside it. The pose is turned the way the engine would turn the live nodes of the same body (its forward axis, not the x axis of its graph, faces the heading), so it keeps its direction when it gains or loses them. Two differences remain at that moment: live nodes of a body that grows upright lie down to swim, while its rest pose stands, and live nodes have their mass centre, not their root, at `position`.
- **Flora on the wire (macro packets are `GNS3` version 3).** A flora entry is a sway solver, not a second body. With `organism_id != 0` it belongs to that anchored organism, which is drawn from the organism list. In an evolved world every entry is of this kind; the simulation runs at most 256 at a time, of which the packet lists all, whatever cells it shows. With `organism_id == 0` it is a plant of its own and brings its node geometry (`nodes`, empty if the simulation keeps none); only the speed benchmark makes these.
  - `sway_q[k] / 127 * sway_max_m` is the displacement from the rest pose of node `k + 1` of the organism, or of `nodes[k]`, in metres in the axes of the cell. **The streamed node positions already contain it**, so a client that draws them moves with the water without doing anything. To exaggerate the sway by a factor `a`, add `(a - 1)` times the displacement and say so on screen. An organism that has muscle as well streams its live nodes, which do not contain it.
  - `modes` are mass-normalised mode amplitudes without their shapes; use the displacements instead. `local_flow` is the water velocity that drives the sway.
  - Macro packets of version 2, without these fields, are still decoded. The other six channels are unchanged and still version 2. `/api/health` reports `wire_version` and `macro_wire_version`.
- **Bandwidth.** One socket carries at most 256 kbit/s of the orbital and 2 Mbit/s of the macro channel, the limits of Gate 3. After a large frame the server skips frames until the average is back under the limit.

---

## 2. Live Wire Pitfalls to Guard in `web-client`
1. **Juvenile `webs` Index Guard**: `OrganismWire.nodes` sends `0..o.nodes` (`n_active`), while `webs` carries adult triangle indices. `sdfWorker.ts` MUST guard `ia < nodes.length && ib < nodes.length && ic < nodes.length` and `parent = n.parent < nodes.length ? n.parent : idx`.
2. **Terrestrial vs Marine Z-Origin**: On subaerial cells (`elev_m >= sea_level_m`), place `node.pos[2] - min_foot_z` flush **on top of** live terrain `elev_m`; on submerged cells, render true 3D water-column depth (`o.position[2]` inside `[elev_m + r, sea_level_m - r]`, showcasing Slice 3's emergent lipid-floater vs mineral-sinker pelagic stratification!).
3. **Live Benthic Sway & Abyssal Bioluminescence**:
   - `MacroPacket.flora` names the anchored organisms that sway (`organism_id`) with their displacements and the water that drives them (`local_flow`, for Gate 4 Assertion #1 `flora sway cos >= 0.7`). It is not a second list of bodies; see "Flora on the wire" in section 1.
   - `OrganismWire.biolum_rgb` + `v_mem_q` (wound depolarization glow!) + Forward+ hydrothermal vent blackbody/plume lights (`GeologyCellWire.flags & 8`) illuminate View 5 (zero pitch-black abyssal frames!).

---

## 3. Dual WebGPU (WGSL) + Full-Parity WebGL2 (GLSL ES 3.0) Rendering Stack
- **Exact GNS3 Binary Decoder (v2, macro channel v3)**: Must decode all 7 channels byte-for-byte matching `protocol/golden_vectors/gns3_*.bin` (`verify.ts`). Zero mock/placeholder data anywhere.
- **`RGBA16F` Core-Filterable Targets**: Never rely on `rgba32float` linear filtering (unfilterable in baseline WebGPU / SwiftShader WebGL2). Run 3-cascade `64x64` FFT ocean butterflies via integer `texelFetch`/`textureLoad` and write sampled wave/HDR/bloom/OIT targets in `RGBA16F`.
- **Single-Blend Additive OIT (WebGPU + WebGL2 Parity)**: Use identical `(ONE, ONE)` additive blending on `RT0 = vec4(C * a * w, a * w)` and `RT1 = vec4(-log(max(1.0 - a, 1e-4)), thickness, 0, 0)`, recovering exact `revealage = exp(-RT1.r)` and translucent mesoglea optical thickness `RT1.g` without requiring `OES_draw_buffers_indexed`.
- **Floating-Origin `f64` Camera (`80 m` globe to `10^-3 m` organism)**: Subtract camera `f64` position on CPU (`posF64 - camF64`), use `depth32float` / `DEPTH_COMPONENT32F` with adaptive `near = clamp(0.02 * camDist, 0.0002, 2.0), far = 600.0` (preserves hardware Early-Z). Support `?backend=webgpu|webgl2`.
- **Welded SDF Organism Mesher (Web Worker) + Antipodal DQ Skinning**:
  - Match `hull.rs`'s **Freudenthal 6-tet Marching Tetrahedra + `4.5*h` margin** (mathematically 0 boundary & 0 non-manifold edges).
  - Tight AABB `[nx, ny, nz]` so slender 8:1 bodies still exceed `> 500` welded vertices.
  - Antipodal quaternion sign alignment (`if (dot(dq_k.real, dq_0.real) < 0) dq_k = -dq_k`).
  - 256 MB LRU GPU buffer cache (call `gl.deleteBuffer` / `gpuBuffer.destroy()` on eviction); pass `gut_fill_q`, `atp_norm_q`, `v_mem_q` as per-instance attributes.
- **Zero-Taxon Biological Tissue Shading**:
  - Shade strictly from per-vertex 11-channel tissue weights + Wyman 2013 analytical multi-Gaussian CIE 1931 `xyz` spectral reflectance from `pigment_nm` + subsurface scattering + iridescent cuticle/calcite sheen + `v_mem_q` bioelectric depolarization glow + `biolum_rgb`. NEVER branch shaders on any taxon/morphotype label!
- **Planetary & Atmospheric Realism**:
  - 2,562-cell icosphere CDLOD terrain (bathymetry, trenches, mid-ocean ridges, continental shelves, rivers, glaciers, sediment/ash/basalt strata, lava strictly gated on `lava_flux > 0`).
  - Hillaire 2020 Rayleigh/Mie atmosphere with impact-winter attenuation `exp(-(tau_dust + 0.5*tau_so2)/max(mu_s, 0.25))` and low soot albedo `omega_0 ~ 0.30` (Gate 4 Assertion #6 `<= 0.6x` sky brightness).
  - ACES Filmic tonemapping + half-res GTAO + bloom + physical DoF + volumetric underwater god-rays/caustics + Cinema Mode / Documentary Director + WebAudio sonification.
- **Observatory Scientific HUD**:
  - Scale Banner, Time-Lapse Console, Drill-Core Paleontology viewer, Muller/Clade Tree, Forking & Ancestor Resurrection Lab, Confocal Microscopy viewer (multi-host Spearman `rho >= 0.9`), and Data-True *Umwelt* panels (alpha `1.0`, integer rects, `imageSmoothingEnabled = false`, monotonic Viridis/Inferno LUT, `--force-color-profile=srgb`).

---

## 4. Gate 4 Offline Shader CI (`naga`) & 12-View Visual QA
- Add `naga` (`wgsl-in` + `glsl-in`) to `verification/Cargo.toml` ONLY AFTER Phase A v2.1 certifies (refresh `Cargo.lock` once).
- GLSL ES 3.00 rules for both `naga` and browser ANGLE: `#version 300 es` at byte 0, no `layout(binding = N)`, explicit float literals (`1.0`), `textureLod`/`textureSampleLevel` inside branches.
- Capture all **12 `1600x900` views** sequentially against live `world-server --static-dir web-client/dist`, pass all automated render-truth pixel assertions, AND **visually inspect every single PNG via `read_file`** (iterating shaders/lighting/composition until genuinely AAA photorealistic!).

## 5. Gate 5 Packaging
- Reproducible `Dockerfile`, `docker-compose.yml`, `scripts/launch.py` (live-tested end-to-end; record `"docker_daemon_available"` honestly if Docker daemon is absent on host), `ARCHITECTURE.md`, `README.md`, and final all-green 5-gate `verification/report/subsystems.json` signed off by **Astra 6.2 + Sol 6.2 + Carbon**.
