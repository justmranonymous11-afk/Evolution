# Genesis Engine v2 | Phase A

This Rust workspace contains a headless planetary model, individual-based ecology, a persistent HTTP/WebSocket server and the evidence used to assess Gates 1–3. The original Phase A contract remains open. The gate matrix records failed and unverified criteria alongside passing measurements.
For live engineering and five-gate certification progress since the initial Phase A baseline, see [docs/PROGRESS_STATUS.md](docs/PROGRESS_STATUS.md).

## Run the server

Linux requires a C compiler, Rust 1.89 or later and util-linux flock. The launcher sets four Cargo build jobs and shares the build lock. From the workspace directory containing Cargo.toml, make a working copy of the exported database to retain the frozen bootstrap.

```sh
scripts/heavy cargo build --locked --release --workspace
mkdir -p run
cp artifacts/canonical.sqlite run/live.sqlite
scripts/heavy target/release/world-server --db run/live.sqlite --checkpoints artifacts/qa_checkpoints --bind 0.0.0.0:8080 --ticks-per-second 512 --mem-budget 3500
```

Run the copy command once. To resume, run the server command against the existing live database. Other devices on the same reachable network can use the host's IP address and port 8080. The server starts at the committed database tick and records new samples immediately. The frozen export includes the complete bootstrap history from tick zero.

| Interface | Content |
|---|---|
| `GET /api/health` | Committed ticks, quarantine state and resident memory |
| `GET /api/qa/checkpoints` | Frozen manifest with seed, tick, provenance, checkpoint and state BLAKE3 |
| `GET /api/qa/checkpoints/{name}` | Validated binary checkpoint |
| `GET /api/history/0/200000` | Full-state historical inspection, scale factors and hash |
| `GET /api/timeline/0/199000` | Nearest earlier quantized temperature, elevation, ice and rain fields |
| `GET /api/globe/0/199000` | Exact replayed globe at the requested tick |
| `GET /api/site/0/200000/17` | Temperature, elevation, runoff, rainfall, plate, crust age, vent and impact marker at a cell |
| `WS /ws?world=0&channel=2&start=0&count=32` | Bounded binary sample stream |
| `WS /ws/replay?world=0&from=190000&rate=0.05` | Interpolated historical physical fields with live and playback tick stamps |
| `POST /api/forks` | Create an isolated world from committed historical state |
| `GET /api/lab/ancestry?world=0&ancestor_tick=0&present_tick=200000&steps=8000` | Replay ancestry and run a private funded competition between historical and contemporary genomes |

The fork request body accepts `{"world":0,"tick":200000,"name":"control","scenario":"identical"}`. Other scenarios are `impact`, `lip`, `low-luminosity` and `salted`. Each live fork has its own SQLite timeline. The service caps custom worlds at three. Launch with `--forks 2` to start an impact custom world and a population-compartment comparison.

## Verification

Node 24 can execute the TypeScript wire checks directly. The numerical assessments and process tests use Python 3.11 or later and the packages listed in `verification/requirements.txt`.

```sh
python -m pip install -r verification/requirements.txt
scripts/verify /tmp/genesis-new-evidence
```

Use a fresh output directory. The complete suite builds under the shared lock, runs tests with a single test thread, executes mutation trials, runs the experiments and measures a live server for at least five minutes. It writes the matrix to the output directory and exits nonzero if an original hard criterion fails or lacks evidence. The delivered run's matrix is in `verification/report/subsystems.json`. To rerun individual experiments, use `target/release/verification --help`.

```sh
scripts/heavy target/release/world-server --planet-only --model-years 20000
scripts/heavy target/release/verification audit
scripts/unit
```

## Workspace

| Crate | Responsibility |
|---|---|
| `protocol` | Shared time and similarity scales, genome and local sensory types, integer stoichiometry, wire schema and golden vectors |
| `sim-world` | Deterministic authoritative transition, five-stratum nutrient pulse, combined ledger and state hash |
| `sim-geo` | 2,562-cell sphere, climate, integer water routing, ice, plate motion, finite-duration forcings and scheduled jobs |
| `sim-life` | Paid individual growth, graph development, mutations, simplified mechanics, local prediction, terrestrial fixture |
| `sim-patho` | Fixed population compartments and passive particle accounting |
| `world-server` | SQLite WAL history, Zstandard state and globe frames, HTTP/WS, fork isolation and ancestry assay |
| `verification` | Frozen thresholds, scientific experiments, targeted mutation oracle, gate matrix |

## Interpreting the experiments

The eight inventories use integer micromoles. NP is a single nutrient equivalent bound to one organic formula unit. Hydrogen is counted in pairs. The exact sea surface has an integer base and rational residual. Model biology and model geology use distinct clocks. The planet-only driver skips idle ticks while executing the same scheduled climate and geology transitions as the live world.

The life model resolves marine individuals in eight local water-column patches. The spherical nutrient field transports a quantized pulse. The climate and ocean-carbon forcing are shared with biology. Intake, organic stock and respiratory ATP are measured at organism level. The 12-pair eruption experiment uses independent planet seeds and a common initial state within each pair. The reported standardized biomass effect uses the between-pair standard deviation. A zero denominator is recorded as undefined.

Checkpoints identify how they were produced. The terrestrial adult was introduced into a measured watershed and funded from existing material. The snowball checkpoint uses reduced luminosity. The impact and LIP checkpoints are paired interventions. Microscopy channel 5 carries host organic material. The disease comparison uses fixed population compartments. These distinctions matter when interpreting evidence about evolutionary emergence and viral coevolution.

See `sim-geo/MODEL.md` for spatial and astronomical approximations and `protocol/wire_fields.json` for the observer channels and units.
