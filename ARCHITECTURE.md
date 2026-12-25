# Architecture

How the parts fit together, checked against the code of 2026-12-25. `docs/MASTER_SPEC.md` is the target, `docs/DECISIONS.md` lists approved departures from it, `docs/PROGRESS_STATUS.md` says what has been proven so far.

## Parts

```
protocol ── shared types, constants, chemistry table, wire formats
   │
   ├─ sim-geo     planet: climate, water, ice, plates, impacts, eruptions
   ├─ sim-life    organisms: development, mechanics, senses, brains, flora
   ├─ sim-patho   viruses, immunity, microbiome
   │      └─────── all three are stepped by ───────┐
   └─ sim-world   one World: the tick, the ledger, ocean chemistry, the state hash
          │
          ├─ world-server   history in SQLite, HTTP and WebSocket, forks, laboratory
          │      └─ web-client   browser view (TypeScript, WebGL2)
          └─ verification   experiments, benchmarks, gate evidence
```

`sim-*` crates do no input or output. The world state is one Rust value (`sim_world::World`) that serializes completely; nothing a tick depends on lives outside it. The planet is an 80 m sphere of 2,562 cells with five water layers. The scales that connect it to Earth are in `protocol::SimilarityFrame` and `TimeScales`, travel with the stream and are explained in `sim-geo/MODEL.md`.

All matter is counted in integer micromoles in a ledger of 13 pools by 14 species. Every reaction moves whole units that balance in eight conserved quantities (C, H2, O, S, Fe, NP, Ca, Ir). `World::audit` recomputes the balance, and no snapshot is written unless it holds. `sim-world/src/flux.rs` carries the nutrient field between cells and layers and is frozen.

## The tick and the clock ladder

One tick is 1/32 s of body time. A model day is 16,384 ticks, a model year 32 days. `World::step` runs in this order: planet, organisms, chemistry and nutrients, viruses. Slower processes run on multiples of the tick:

| Every | What |
|---|---|
| 1 tick | movement, brains, senses, feeding, growth, death |
| 8 ticks | ocean chemistry and nutrient transport, registration of newborns |
| 16 / 32 ticks | viral particles in the water / viruses and immunity inside hosts |
| 64 ticks | weather, a zero-mean disturbance that the climate never sees |
| 1,024 ticks | rock weathering by roots |
| 1 day | climate: radiation, rain, snow, sea ice |
| 8 days | rivers, land ice and sea level |
| 1 year | plates, orbit, volcanic background |

Rivers, ice and plates are jobs: a pure function of inputs frozen at launch, computed on another thread and applied at a fixed later tick (2,048, 8,192 and 65,536 ticks). If the result is late, that tick waits. The inputs are part of the saved state, so a job in flight survives a crash. Slow geology is sped up by declared factors: geology 20,000, orbit and ice 1,000.

## Determinism

The same seed and profile give the same bytes on any number of threads and on any x86-64 processor. The rules behind that:

- Random numbers come from a hash of seed, tick, entity and purpose, never from a shared generator.
- Parallel work is cut into chunks of constant size, and organisms are kept sorted by cell and id.
- `libm` supplies all transcendental functions, because those of the platform differ.
- AVX2 and SSE2 kernels are chosen at run time and give the same bits as the plain code. No fused multiply-add, no fast-math, no `-C target-cpu=native`.
- No hash-map iteration in simulation state.

`World::hash` is the BLAKE3 of the serialized world. `scripts/static_audit.py` checks part of these rules in the source, together with the ban on species labels, on global knowledge in brains and on recursion.

A named physics profile (`sim-life/src/profile.rs`: `v21-base`, `v21-base-16k`, `v21-r2`, `v21-r3`) fixes every optional mechanism. The server creates worlds with `v21-base`; a checkpoint keeps the profile it was made with.

## Saved worlds

A checkpoint (`.gnsz`) is `GNSC`, a format number (now 15), the length and BLAKE3 of the content, then the zstd-compressed bincode of the world. The hash is verified on reading. Formats 3 to 9 and 11 to 14 are converted on reading, with notes about what was filled in (`world-server/src/history.rs`); 1, 2 and 10 are refused.

The server's database is SQLite in WAL mode:

| Table | Holds |
|---|---|
| `worlds` | id, name, first and newest tick, reason if stopped |
| `snapshots` | a checkpoint every 8,192 ticks |
| `chunks` | a small trace of every tick |
| `globe_frames` | quantized planet fields every 2,048 ticks |
| `phylogeny` | parents, birth and genome hash of every organism |

Any past tick is rebuilt by stepping forward from the snapshot before it, which determinism makes exact. Field probes are the exception: they change the live world but are not recorded, so ticks between a probe and the next snapshot are rebuilt without it, and a restart in that span loses it.

## Stream

Binary, little-endian, seven channels: orbital, macro (organisms), geology, weather, microscopy, acoustic, predictive. `GNS2` carries plain numbers, `GNS3` version 2 carries structured packets and is what the browser reads. `protocol/wire_fields.json` names every field and unit. Samples in `protocol/golden_vectors/` are checked from Rust and TypeScript, so both sides must change together.

## Server

One thread steps all worlds and writes the database. Nobody else touches a live world:

- A batch of 1 to 64 ticks, aimed at 125 ms, is committed as one transaction. Batches end at multiples of 64, so snapshots fall on the same ticks everywhere.
- After a commit the thread may publish an immutable copy. Every request and socket reads the newest copy and never waits for a tick. It can be a few ticks old. Copying is held to about 10% of the run time while someone reads, 1% otherwise.
- Changes from outside (forks, new worlds, field probes) enter a queue that this thread empties between batches.
- A fault in a fork stops that fork only. A fault in world 0 stops the server.
- History reads, assays and QA checkpoints run elsewhere, one of a kind at a time, because each holds a whole world in memory. The server stops itself at 90% of `--mem-budget`; the committed ticks are kept.

World 999 is a slot for one paused QA checkpoint. There is no login: whoever reaches the port can watch, fork and probe. `docs/PHASE_B_ARCHITECTURE.md` section 1 has the measurements behind these choices.

The server does not lock its database. `scripts/launch.py` does, and it also refuses a database that any other program has open. A server started by hand on an open database is not refused.

## Browser client

`web-client/` has no runtime dependencies. A strict decoder turns packets into plain types, a timeline places the picture between two streamed states, and web workers build one closed hull per body plan. The camera is computed in double precision; positions reach the graphics card relative to the eye, and depth is logarithmic, which allows one zoom from the whole planet to a single organism.

Passes of one frame (`src/render/renderer.ts`): shadow map, ground, contact shadows, creatures, then `medium` (sea surface, water, air and clouds over the finished scene), suspended particles, lens blur, bloom, film. The planet's fields are cube maps, refreshed at most every 1.5 s. Tissue colours come from streamed tissue fractions and pigments, never from a species label. `web-client/README.md` lists what is streamed and what is illustration.

`src/render/shaders/index.ts` joins the shared shader parts. The offline check runs that same file through `web-client/scripts/shader-sources.mjs`.

## Verify

| Command | Shows |
|---|---|
| `scripts/unit` | all Rust tests, wire samples in TypeScript, launcher tests |
| `cargo test --release -p verification --test shaders` | every shader program parses and validates (naga, and glslangValidator if installed; `-- --include-ignored` requires it) |
| `node web-client/scripts/compile-shaders.mjs` | the same programs in a real WebGL2 context |
| `(cd web-client && npm run typecheck && npm test)` | the client's own tests |
| `python3 scripts/static_audit.py OUT.json` | banned constructs |
| `python3 scripts/packaging_evidence.py --out DIR` | launcher and container, run for real |
| `scripts/verify DIR` | Gates 1 to 3 in full; takes hours |
| `python3 scripts/assess.py --out DIR --report DIR` | the gate matrix from the evidence in `DIR` |

Thresholds are in `verification/gates.toml`, whose hash is compiled into the checks. Missing or unreadable evidence counts as unverified, never as passed; so does packaging evidence from before a change to the packaging files, and a shader check that ran without glslangValidator. The first command writes to `artifacts/` unless given a folder.

## Not finished

- Gate 1 passed on the older physics only. Gates 2 and 3 have not passed. In particular no world has yet evolved steered swimming to the required strength.
- There is no WebGPU renderer, so no WGSL either; the client is WebGL2 only.
- Of the 12 views of Gate 4, single pictures of the planet, the sea bed and organisms exist. Panels for time-lapse, drill cores, microscopy, sound and brains do not, and no automated truth check of any view does.
- The seven checkpoints in `artifacts/qa_checkpoints/` date from format 1. The server lists them and hands them out but cannot load them; new ones come from the next full gate run.
- Anchored flora is streamed without size or shape and therefore not drawn.
- The client has been seen only in headless Chromium with software rendering, never on a real graphics card.
- `--scale-tier high` has not been tested on a large machine.
