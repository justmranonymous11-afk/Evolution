# Genesis Engine v2 | Phase A

This Rust workspace contains a headless planetary model, individual-based ecology, a persistent HTTP/WebSocket server and the evidence used to assess Gates 1–3. The original Phase A contract remains open. The gate matrix records failed and unverified criteria alongside passing measurements.
For live engineering and five-gate certification progress since the initial Phase A baseline, see [docs/PROGRESS_STATUS.md](docs/PROGRESS_STATUS.md).

How the parts fit together is described in [ARCHITECTURE.md](ARCHITECTURE.md).

## Start

```sh
python3 scripts/launch.py
```

This builds the server and the browser client when they are missing or out of date, starts the server, waits until it answers and prints the address to open. Ctrl-C stops it cleanly; the same command continues the same world. It needs Python 3.11, Rust 1.89, Node 22.13 (each or later) and a C compiler (on Windows the Visual Studio build tools), and says which of them is missing. The first build takes several minutes.

The world is kept in `run/live.sqlite`. An existing world is always continued and never replaced. A world that is open already is refused, by the launcher and by `world-server` itself. The server listens on this computer only.

Builds share one lock with every other command under `scripts/heavy`. If one of those is running, the launcher says so and waits; `--no-build` starts what is already built.

| Option | Effect |
|---|---|
| `--lan` | let other devices in the local network connect: everybody can look, watch and write notes, and only the owner can change the world (see below) |
| `--db FILE`, `--data DIR` | another world |
| `--bootstrap FILE.gnsz` | begin a new world from a checkpoint instead of tick 0 |
| `--port N` | a fixed port; otherwise the first free one from 8080 |
| `--binary FILE`, `--static-dir DIR`, `--no-build`, `--no-web` | use what is there, or leave the client out |

Tested on Linux. The Windows branches (file lock, port check, Ctrl-C) are written but have not been run there.

### In a container

```sh
docker compose up --build
```

Then open `http://localhost:8080/`. The world lives in the volume `genesis-engine_world`. `GENESIS_PORT` and `GENESIS_BIND` change the address, `GENESIS_ARGS` adds server options and `GENESIS_IMPORT` names a folder that appears as `/import`:

```sh
GENESIS_IMPORT="$PWD/saves" GENESIS_ARGS="--bootstrap /import/world.gnsz" docker compose up --build
```

The image is a small Debian with the server and the built client. The server runs without root rights on a read-only file system, only the volume is writable, and the health check asks `/api/health`. `docker compose stop` ends it cleanly. `GENESIS_OWNER_KEY` sets the owner's key, and `GENESIS_COMMIT=$(git rev-parse HEAD)` at build time lets the page name the engine it runs.

It is compiled with the same flags as outside a container, never with `target-cpu=native`: the engine forbids that flag, and the image has to run on any x86-64 processor. Leaving it out cost nothing in the one comparison made (Xeon with AVX-512, one thread, 128 ticks of an evolved world, six pairs of runs on a busy machine): with the flag the same ticks took 11% more processor time in the median and ended in the same state. The single timings were not kept, so take this as an indication only.

Tested on Linux with Docker 29: build, health, page, stop, a new container on the same volume, and a start from an evolved checkpoint, which had the same state hash after 192 ticks as the server outside the container. In that build the two build stages used copies of the pinned images that also trust the certificate of the test machine's network proxy. Docker Desktop and ARM processors have not been tried.

### Who may do what, and which files belong together

Everybody who reaches the server can look, begin a blind watch and leave notes; notes wait until the owner lets them be shown. Changing the world, making copies of it and reading the waiting words is for the owner. Set `GENESIS_OWNER_KEY` to a long random text before the start and send it as the header `X-Genesis-Owner`. Without a key only this computer is the owner, and only while the server listens on `127.0.0.1`; with `--lan`, in the container or with `--bind 0.0.0.0` and no key, nobody is.

Beside `live.sqlite` the server keeps `live.record.sqlite` (births, deaths and lines of parents) and `people.sqlite` (what people saw and wrote). Copy or move them together, with the server stopped. `python3 scripts/log_owner.py --help` shows how to read, show or delete waiting words, `python3 scripts/check_log.py --help` how to check that nobody changed the log.

A mature world writes a full copy of itself every 8,192 ticks. `--thin-copies` keeps only the first, the newest 32 and every 65,536th; births, deaths and bodies all stay.

## Run the server by hand

Linux requires a C compiler and Rust 1.89 or later. `scripts/heavy` sets four Cargo build jobs and holds the build lock until its command ends, so a server that stays up is started without it. Run these commands from the workspace directory containing Cargo.toml, and only one server per database.

```sh
scripts/heavy cargo build --locked --release --workspace
target/release/world-server --db run/live.sqlite --checkpoints artifacts/qa_checkpoints --bind 127.0.0.1:8080 --ticks-per-second 512 --mem-budget 3500
```

The server creates the database if it does not exist. There are three ways to start it:

- As above, a new world begins at tick 0 with its 16 founders.
- With `--bootstrap FILE.gnsz`, a new database begins at the tick of that checkpoint. The current format is 15; most older ones are converted, but not format 1, which the committed files in `artifacts/qa_checkpoints/` have. An unreadable checkpoint is reported and no database is created.
- `artifacts/canonical.sqlite` is the export of a full verification run, with the complete history from tick 0. It is too large for git, so a fresh clone does not have it. After a verification run, copy it once with `cp artifacts/canonical.sqlite run/live.sqlite` to keep the export itself unchanged.

To resume, run the same command again: an existing database continues at its committed tick and `--bootstrap` is ignored. With `--bind 0.0.0.0:8080` other devices on the same network can use the host's IP address and port 8080. `--static-dir DIR` also serves a built browser client (a folder with `index.html`) on that port.

### See the world in a browser

`web-client/` draws the planet, the sea bed and single organisms from the live stream. Build it once with Node 22 or later, then let the server host it:

```sh
(cd web-client && npm ci && npm run build)
target/release/world-server --db run/live.sqlite --checkpoints artifacts/qa_checkpoints --bind 127.0.0.1:8080 --static-dir web-client/dist
```

Open `http://localhost:8080/`. Start from an evolved world with `--bootstrap FILE.gnsz`; a new world holds only its 16 founders. Controls, options and what is streamed or illustrative are listed in [web-client/README.md](web-client/README.md).

`--ticks-per-second` is an upper limit. A mature world with thousands of organisms runs at a few ticks per second. Readers do not slow down with it: they get the newest published copy of the world, which can be a few ticks old.

| Interface | Content |
|---|---|
| `GET /api/health` | Committed ticks, quarantine state, active QA checkpoint and resident memory |
| `GET /api/qa/checkpoints` | Frozen manifest with seed, tick, provenance, checkpoint and state BLAKE3 |
| `GET /api/qa/checkpoints/{name}` | Validated binary checkpoint |
| `POST /api/qa/activate/{name}` | Load a checkpoint as the paused world 999, replacing the previous one; the body may hold `{"step_ticks": 256}` (at most 8,192) |
| `GET /api/organisms/0?cell=17&offset=0&limit=256` | Live organisms in `(cell, id)` order: cell, nodes, position, biomass, generation, viral load and strain epitopes; at most 1,024 per page |
| `GET /api/cells/0` | Number of live organisms and plants in each of the 2,562 cells |
| `GET /api/history/0/200000` | Full-state historical inspection, scale factors and hash |
| `GET /api/timeline/0/199000` | Nearest earlier quantized temperature, elevation, ice and rain fields |
| `GET /api/globe/0/199000` | Exact replayed globe at the requested tick |
| `GET /api/site/0/200000/17` | Temperature, elevation, runoff, rainfall, plate, crust age, vent and impact marker at a cell |
| `WS /ws?world=0&channel=2&start=0&count=32` | Bounded binary sample stream |
| `WS /ws?world=0&channel=2&format=gns3&count=512&aoi_cell=17` | Organism frames around one cell; a quarter of the frame shows the cells before it |
| `WS /ws/replay?world=0&from=190000&rate=0.05` | Interpolated historical physical fields with live and playback tick stamps |
| `POST /api/forks` | Create an isolated world from committed historical state |
| `GET /api/lab/ancestry?world=0&ancestor_tick=0&present_tick=200000&steps=8000` | Replay ancestry and run a private funded competition between historical and contemporary genomes |

The ticks in these examples exist only in a database that has reached them. The fork request body accepts `{"world":0,"tick":200000,"name":"control","scenario":"identical"}`. Other scenarios are `impact`, `lip`, `low-luminosity` and `salted`. Each live fork has its own SQLite timeline. The service caps custom worlds at three. Launch with `--forks 2` to start an impact custom world and a population-compartment comparison.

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
| `verification` | Frozen thresholds, scientific experiments, targeted mutation oracle, gate matrix, shader check |

## Interpreting the experiments

The eight inventories use integer micromoles. NP is a single nutrient equivalent bound to one organic formula unit. Hydrogen is counted in pairs. The exact sea surface has an integer base and rational residual. Model biology and model geology use distinct clocks. The planet-only driver skips idle ticks while executing the same scheduled climate and geology transitions as the live world.

The life model resolves marine individuals in eight local water-column patches. The spherical nutrient field transports a quantized pulse. The climate and ocean-carbon forcing are shared with biology. Intake, organic stock and respiratory ATP are measured at organism level. The 12-pair eruption experiment uses independent planet seeds and a common initial state within each pair. The reported standardized biomass effect uses the between-pair standard deviation. A zero denominator is recorded as undefined.

Checkpoints identify how they were produced. The terrestrial adult was introduced into a measured watershed and funded from existing material. The snowball checkpoint uses reduced luminosity. The impact and LIP checkpoints are paired interventions. Microscopy channel 5 carries host organic material. The disease comparison uses fixed population compartments. These distinctions matter when interpreting evidence about evolutionary emergence and viral coevolution.

See `sim-geo/MODEL.md` for spatial and astronomical approximations and `protocol/wire_fields.json` for the observer channels and units.
