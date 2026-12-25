# Observatory API

The contract between three lanes that work at the same time: **S** (server), **A** (picture and frame), **B** (sheets and drawings). It lists every address the interface needs, says what each answers in every state, and says who may change what. The types and the run-time checks are in `web-client/src/net/contract.ts`. The seam between A and B is `web-client/src/sheets/host.ts`. Example answers are in `web-client/test/fixtures/observatory/`, written by `scripts/contract_fixtures.py`. `web-client/test/contract.test.ts` fails when this file, the types and the examples do not agree.

Examples below are shortened: a list shows one entry. Values come from real history files unless the example file says otherwise in `_fixture.made`.

## 1. Rules for every address

**Marks.** "now" means the server has it today. S1 to S6 name the server step that adds it. An address that is not there yet answers 404 with some other text; the page then leaves the sentence out. It never shows a stand-in value.

**Names and units.** Keys are snake_case. The unit is the end of the key: `_mm`, `_mm_s`, `_m`, `_k`, `_nm`, `_ticks`, `_s`. A key without a unit is a count, an id, or a share from 0 to 1. Ticks, ids and counts are whole numbers. Hashes are lower-case hex: 16 digits for a gene hash or a world key, 64 for BLAKE3, 40 for a commit. Numbers that can pass 2^53 (tags, random draws) are hex text in new answers. Times are UTC, whole seconds: `2026-12-25T02:00:00Z`. Days are `2026-12-25`.

**Null** means "not known" or "does not apply". It never stands for zero, and a key is never left out. The server may add keys; the page ignores those it does not know.

**Keys that came later.** An older server, and an entry that an older server stored, does not have these. The page then reads them as the last column says, and everything else must be there. The types do this with `added`.

| Answer | Key | Without it |
|---|---|---|
| `GET /api/organism/{world}/{id}` | `gut_fill` | `null` |
| `GET /api/line/{world}/{id}` | `steps[].birth_genes` | `null` |
| `GET /api/fate/{world}/{id}` | `birth_genes` | `null` |
| `GET /api/portrait/{world}/{tick}/{id}` | `birth_genes` | `null` |
| `GET /api/status/{world}` | `record` | `"open"` |
| `GET /api/since/{world}` | `followed[].woke_between` | `null` |
| `POST /api/watches` | `begin_from_tick` | `null` |
| `POST /api/watches` | `draw.secret_seq` | `null` |
| `POST /api/watches` | `draw.secret_hash` | `null` |
| `POST /api/watch/{seq}/answer` | `late` | `false` |
| `POST /api/watch/{seq}/answer` | `counts_by_lot` | `null` |
| `GET /api/watches/{world}` | `counts_by_lot` | `null` |
| `GET /api/watches/{world}` | `days[].counts_by_lot` | `null` |
| `POST /api/specimens` | `birth_genes` | `null` |
| `POST /api/specimens` | `genes_changed_since_birth` | `null` |
| `GET /api/specimen/{number}` | `genes_changed_since_birth` | `null` |
| `GET /api/log` | `entries[].data.late` | `null` |
| `GET /api/log` | `entries[].data.track` | `null` |
| `GET /api/log` | `entries[].data.candidates` | `null` |
| `GET /api/log` | `entries[].data.drawn_in_cell` | `null` |
| `GET /api/log` | `entries[].data.secret_seq` | `null` |
| `GET /api/log` | `entries[].data.value` | `null` |
| `GET /api/log` | `entries[].data.index` | `null` |
| `GET /api/log/check` | `draws` | `null` |
| `POST /api/mine/delete_words` | `cleared` | `null` |
| `GET /api/owner/waiting` | `log` | `null` |
| `POST /api/owner/words` | `cleared` | `null` |
| `GET /api/question/{world}` | `tests[].mutation_rate` | `null` |
| `GET /api/question/{world}` | `tests[].source` | `null` |

Those of `entries[].data` belong to entries of the kind `watch`. `GET /api/entry/{seq}` and `GET /api/mine` give entries in the same shape, so the same holds for them.

**World.** `{world}` is the number from `/api/health`. The main world is 0, copies are 1 and up, and the one open prepared world is 999. Numbers are used again after a restart, so every new answer about one world starts with these three keys:

| Key | Meaning |
|---|---|
| `world` | the number that was asked for |
| `world_key` | which world this is, whatever number it has. 16 hex digits, see below |
| `tick` | the committed tick for which the answer is true |

`world_key` is the first 16 hex digits of BLAKE3 over a text. For the main world that is `{seed}|{start digest}|{engine commit}`: the decimal seed, the 64-digit digest of the first stored copy, the 40-digit commit (empty when the program does not know it), joined by `|`. Every other world adds `|{world}`, its number: two copies made at the same tick begin alike, and only the number tells them apart. A database gives a number to one world only.
- The key is made once, when the record of the world begins, and is stored with the record. It stays the same after a restart, and also when a newer program goes on with the same world. The commit in it is that of the program that **began** the record.
- A record from before this rule keeps the keys it has. Two copies in it can still share one.
- A prepared world has no record. It gets the same key each time the same file is opened by the same program.

A request may carry `?world_key=`. When it is not the key of the running world, the answer is 409 `world_restarted`. Requests that write to the log must carry it in the body.

**Refusals.** Every new address refuses in one shape, whatever the reason:

```json
{"error": {"code": "limit_reached", "text_key": "limit_specimens",
  "text": "The log takes 20 specimens a day from one browser. This one was not stored.",
  "values": {"limit": 20}}}
```

`code` is the class, `text_key` the exact sentence from section 9, `text` that sentence filled in and ready to show, `values` what was filled in. The addresses marked "now" answer refusals in plain text (400, also for an unknown world; 404; 409; 429; 503). They may keep that. `readRefusal` in the types gives null for them.

**Paging.** Newest first, with `limit` and `before` (log numbers), and `next_before` in the answer: null on the last page. Things in order of ticks go forward with `from` and `next_from`. The line pages by step.

**Keys of people.** The page makes 32 random bytes once, keeps them in the browser (`localStorage genesis.key`, 64 hex digits) and sends them as the header `X-Genesis-Key` with every request of section 6 to 8. The server stores only BLAKE3 of those 32 bytes. The owner's key is in the header `X-Genesis-Owner`. The server reads it from the environment (`GENESIS_OWNER_KEY`). When none is set, owner addresses answer only while the server listens on a loopback address, and refuse with 401 `owner_only` otherwise. A request that changes something and has an `Origin` other than the page's own host gets 403 `other_origin`.

**Sending again.** An answer can get lost on its way. So every request that stores an entry takes a `request_id`: 32 hex digits (16 random bytes) that the page makes for this one entry and keeps until it has an answer. These six take it: `POST /api/watches`, `/api/watch/{seq}/answer`, `/api/specimens`, `/api/notes`, `/api/predictions`, `/api/plans` (`STORED_ONCE` in the types).
- The first time the answer is 201. The same browser key with the same `request_id` and the same body gets the **first answer again**, with status 200, and nothing is stored twice. This holds after a restart, for two requests that arrive at once, and also when the request would be refused by now: because the limit is reached, the world has ended or the watch is closed. Only `words` in the answer are those of now.
- The same id with another body, or at another address, is refused: `bad_parameter` with `name` `request_id`, "it was used for something else". So is an id that is not 32 hex digits.
- A refusal is not remembered: the same id can be sent again after it.
- The id is not in the log and not in its hashes. The server keeps only hashes that hold it.
- Without a `request_id` a request is stored each time it comes, as before. `People.send` puts one in when the caller names none. The page sends through `Once` (`src/net/people.ts`): while an answer is lost, the very same id and body go out again, and the fields cannot be changed. Only an answer or a definite refusal ends that. Until then the page says "No answer came. It may or may not be stored."
- A look takes none. Its `visit` does the same, and with an id the server would have to store which browser looked. `delete_words` and the words of the owner need none: a second time changes nothing.

**Cost.** Each address has a cost note. "View" reads the published copy of the state and never waits for the simulation. "Reader" uses a read-only database connection on a blocking thread. "Replay" steps a copy of the world forward and holds the one replay turn. **Never** may an address below do counting, hashing, searching, compression or disk work on the simulation thread. The simulation thread may only append rows that already lie in memory.

**What lane S must record for this** (S2, S3), because the engine does not hand it over today:
1. Deaths, with tick, cause and place, from the full list of each step. The ring `recent_deaths` holds only 512.
2. A new cell at a vent. It gets no row in the family record today and is not counted as a birth.
3. Rows for the *dormant* bodies too when a world starts from a stored state. Today only awake ones and the newest 8,192 births get a row: in the example file 44,653 of 48,419 dormant bodies have none, and 103 of them had woken 960 ticks later.
4. Bodies (`GET /api/portrait`) with each stored copy.

Then this holds at every tick: `founders + vent_cells + births - deaths = living + dormant`.

## 2. Existing addresses the interface uses

### `GET /api/health`
Now. Cost: view. No parameters.
```json
{"worlds": [[0, "canonical", 47195, null]], "qa": null, "rss_bytes": 1843200000,
 "wire_version": 2, "wire_formats": ["gns2", "gns3"], "scale_tier": "standard"}
```
Each world is `[number, name, committed tick, why it was stopped or null]`. `qa` is null or the open prepared world: `{"world": 999, "name": "lip-eruption", "tick": 202304, "paused": true}`. Two answers with a higher tick are the proof for "This world goes on whether anybody looks or not."

### `GET /api/cells/{world}`
Now. Cost: view.
```json
{"world": 0, "tick": 40960, "cells": 2562, "total_organisms": 8192, "total_plants": 0, "organisms": [3], "plants": [0]}
```
`organisms` and `plants` have one count for each of the 2,562 places. Dormant bodies are not counted. Everything is 0 when nobody is awake.

### `GET /api/organisms/{world}`
Now. Cost: view. Query: `cell` 0 to 2561 (left out: all places), `offset` from 0, `limit` 1 to 1024 (default 256).
```json
{"world": 0, "tick": 40960, "cell": 951, "total": 9, "offset": 0, "next_offset": 4,
 "organisms": [{"id": 71006, "cell": 951, "nodes": 5, "position": [-0.29, 0.1, -6.3], "biomass": 27, "generation": 76,
                "viral_load": 0.0, "strain_epitopes": []}]}
```
`biomass` is micromoles of carbon. `position` is metres east and north of the middle of the place, and metres above the zero level.

### `GET /api/organism/{world}/{id}`
Now, with seven more keys from S2. Cost: view. **Only for a body that is awake.** Otherwise 404: today with the text "unknown organism", from S2 on with `not_awake`, whose `values.state` is `dormant`, `dead` or `unknown`. Ask `/api/fate` for the rest. So "this address answers for this id" stays the test for "it is awake".
```json
{"world": 0, "tick": 40960, "id": 73166, "parent": 71006, "second_parent": 0, "generation": 77, "cell": 2361, "biomass": 27,
 "atp_uj": 146934, "nodes": 5, "position": [-0.29, 0.1, -6.3], "heading_rad": 0.14, "pigment_nm": 660, "surface_tags": [7640891576956012808],
 "self_tag": 11912009170470909681, "plan_horizon": 0, "phenotype": [5, 1, 0.5, 0.5, 0.3, 0.4], "tissue_simplex": [0.45], "brain_mse": 0.0125,
 "patho": null,
 "world_key": "211fa1650a6f6237", "birth_tick": 35472, "genome_hash": "db5ad3289fb9e777",
 "own_speed_mm_s": 0.573, "drift_speed_mm_s": 0.0207, "holds_bed": false, "gut_fill": 0.19}
```
- The last seven keys are new (S2). `parent` and `second_parent` are 0 when there is none, as today; new addresses use null.
- `own_speed_mm_s` is the engine's `active_speed_ms` times 1,000, and `drift_speed_mm_s` is `drift_speed_ms` times 1,000. Both are level: a body that sinks or rises has 0 in both for that part. 0 own speed: "It is not pushing". `holds_bed` true: "It holds on to the bed".
- `gut_fill`, 0 to 1, says how recently it was fed, not how much is in it: each portion adds 0.25, each bite of another body 0.35, and every 8 ticks 8 % of what is left goes away. Nothing in the simulation reads it.
- `surface_tags` and `self_tag` pass 2^53, so a browser reads them wrongly. The page does not use them.
- `patho` is null or `{"infections": [...], "memory": [...]}`.

### `GET /api/timeline/{world}/{tick}`
Now. Cost: reader, one row. The newest stored planet that is not later than `tick`. There is one every 2,048 ticks and at each stored copy.
```json
{"tick": 40960, "elevation_mm": [2210], "temperature_centikelvin": [30735], "ice_mm": [0], "precipitation_umol_day": [84089307],
 "biomass_umol": [195], "albedo_q": [41], "cloud_q": [12], "sea_level_m": 0.0, "dust_tau": 0.0, "sulfate_tau": 0.0}
```
Every list has 2,562 values. `albedo_q` and `cloud_q` run from 0 to 255.

### `GET /api/drill/{world}/{tick}/{cell}`
Now. Cost: replay up to 8,192 ticks, so **ask only for `newest_copy_tick`** from `/api/status`, where nothing is replayed.
```json
{"world": 0, "tick": 40960, "cell": 951,
 "site": {"elevation_m": -6.844, "precipitation_umol_day": 54752554, "runoff_umol_day": 0, "temperature_k": 303.73, "ice_m": 0.0,
          "plate": 1, "crust_age_myr": 12.818, "vent": false, "ir_umol": 0},
 "layer_count": 20, "total_strata_ir_umol": 0, "fossil_count": 18,
 "layers": [{"age_kyr": 0, "deposited_tick": 9272, "thickness_mm": 20, "lithology": "PelagicOoze", "delta13c_x10": -120, "ir_umol": 0, "flags": 8,
             "fossil": {"tick": 9272, "genome_hash": [69, 165, 149, 130, 89, 111, 131, 16], "nodes": 1, "mineral_q": 68, "symmetry": 2,
                        "soft_body_preserved": false, "phenotype": [1, 0, 0, 0, 0, 0.55]}}]}
```
- `layers` is **oldest first**: the last entry is the surface. At most 64; when there are more, two old neighbours are joined.
- `lithology`: `Basalt`, `Carbonate`, `PelagicOoze`, `Sandstone`, `VolcanicAsh`, `Diamictite`, `ImpactEjecta`.
- `age_kyr` stays 0 for everything laid down since the world began. Show `deposited_tick` as the age and call the oldest layer "older than this world".
- No place is ever without layers: "No layers here yet" is one layer, the crust itself.
- A fossil has no organism id. `fossilHash` in the types turns its eight bytes into the usual gene hash. The body is the one with that hash in `/api/fate` whose death tick is the fossil's `tick`; several may fit, and then none is named.

### `GET /api/qa/checkpoints`
Now. Cost: a file. The stored files of the prepared worlds. The page uses `/api/prepared`, which also says what is missing.
```json
[{"name": "canonical-200k", "file": "canonical-200k.gnsz", "tick": 200000, "seed": 20261126, "state_blake3": "08af…", "file_blake3": "0600…",
  "provenance": "Full individual-based …", "certified": false}]
```

### `POST /api/qa/activate/{name}`
Now. Cost: loads a world on a blocking thread, seconds. Body `{"paused": true}`; `step_ticks` 0 to 8192 for the owner. Opens a prepared world as world 999 for everybody, in place of the one that was open. From S1 on: without the owner's key only `{"paused": true}`, and once a minute for the whole server (429 `try_again`).
```json
{"world": 999, "name": "lip-eruption", "tick": 202304, "checkpoint_tick": 202304, "paused": true, "state_blake3": "3adf…",
 "provenance": "…", "certified": false, "format_version": 15, "load_notes": []}
```

### `POST /api/lab/imagination`
Now. Cost: view, a copy of one network. Body `{"world": 0, "organism_id": 88871, "action_plan": [[0.2, 0, 0, 0]]}` with 1 to 32 steps.
```json
{"world": 0, "tick": 40960, "organism_id": 88871, "horizon": 1, "sandboxed": true, "best_action": [0.2, 0, 0, 0], "predicted_s_hat": [0.4]}
```
**An unknown id is answered for the first organism of the list.** The page must compare `organism_id` with the id it asked for and show nothing when they differ.

### `POST /api/microscopy/confocal`
Now. Cost: view. Body `{"world": 0, "host_id": 88871, "probe_a": "1", "probe_b": "2"}`. Without `host_id` the server picks an infected body itself, so always name the host.
```json
{"world": 0, "tick": 40960, "host_id": 88871, "probe_a": 1, "probe_b": 2, "fluorescence_a": 0.25, "fluorescence_b": 0.0, "voxel_count": 4,
 "packet": {"host_id": 88871, "voxels": [{"pos_local": [0, 0, 0], "radius_m": 0.0054, "dapi_tissue": 0.8, "cy5_immune": 0.1, "loads": [[3, 1, 0.25]]}]}}
```

**Streams (now).** `GET /ws` with `world`, `channel` 1 to 7 and `format=gns3` streams binary frames (orbital, macro, geology, weather, microscopy, acoustic, predictive). Their layout is in `web-client/src/wire/gns3.ts`. An acoustic or predictive stream answers zeros for an organism that is not awake. `GET /ws/replay?world&from&rate` streams text for 16 fixed bodies; the interface does not use it.

## 3. Existing addresses the interface does not use

They stay as they are. They are listed so that nobody builds them twice.

### `GET /api/history/{world}/{tick}`
Now. Cost: replay. `tick`, `hash` (state hash), `frame` (scales: `radius_m`, `adult_m`, `ocean_depth_m`, `relief_m`, `coriolis_s`, `horizontal_m`, `ocean_speed_ms`, `air_speed_ms`, `gravity_ms2`), `time_scales` (`division_ticks`, `generation_ticks`, `glacial_ticks`, `wilson_ticks` and more), `life` (`population`, `spore_count`, `births`, `deaths`, `max_nodes`, `max_generation` and more), `patho` (`active_strains`, `live_infected_hosts`, `dormant_infected_spores`, `prevalence` and more), `pending`, `ledger` (eight element totals as text).

### `GET /api/globe/{world}/{tick}`
Now. Cost: replay. `tick` and `sites`: 2,562 times the `site` of the core above (`elevation_m`, `precipitation_umol_day`, `runoff_umol_day`, `temperature_k`, `ice_m`, `plate`, `crust_age_myr`, `vent`, `ir_umol`).

### `GET /api/site/{world}/{tick}/{cell}`
Now. Cost: replay. One such site: `elevation_m`, `precipitation_umol_day`, `runoff_umol_day`, `temperature_k`, `ice_m`, `plate`, `crust_age_myr`, `vent`, `ir_umol`.

### `GET /api/phylogeny/{world}`
Now. Cost: reader. `limit` up to 4096 (default 512). `world`, `live_population`, `isolated_clades`, `max_generation`, `rows` newest first: `id`, `parent_a`, `parent_b` (0: none), `birth_tick`, `generation`, `genome_hash`. `/api/line` replaces it.

### `GET /api/slowmo/{world}/{tick}`
Now. Cost: memory, disk, or a replay. `source` (`qa`, `ram`, `disk`) and `sample`: `tick`, `par`, `temperature_k`, `sea_level_m`, `pose_count`, `poses` (16 times `id`, `cell`, `nodes`, `pos`, `heading`).

### `GET /api/lab/ancestry`
Now. Cost: two replays and a trial, minutes. `world`, `ancestor_tick`, `present_tick`, `steps` 1 to 60000, `ancestor_id`, `present_id`. Answers `historical_tick`, `present_tick`, `assay_ticks`, `source_organism_ids`, `genome_blake3`, `cohort_order`, `initial_counts`, `end_counts`, `descendant_births`, `cohort_deaths`, `log_population_growth`, `relative_fitness_w`, `undefined_ratio_reason` and more.

### `GET /api/lab/causal`
Now. Cost: view. `world`, `baseline`. `world`, `tick`, `temperature_k`, `sea_level_m`, `par`, `dust_tau`, `sulfate_tau` and more. **Never use its differences**: the two worlds can stand at different ticks.

### `POST /api/forks`
Now. Body `{world, tick, name, scenario}`. Answers `{"world": 1}`. It copies the world **on the simulation thread** and may replay 8,192 ticks there; no copy can be closed again. From S1 on only for the owner. S6 does not use it.

### `POST /api/worlds`
Now. Body `{name, seed, ...}`. Answers `{"world": 2}`. From S1 on only for the owner.

### `POST /api/probe`
Now. Body `{world, cell, kind, magnitude}`, `kind` one of `nutrient-pulse`, `acoustic-pulse`, `thermal-pulse`. Answers `world`, `tick`, `cell`, `kind`, `applied`. It changes the world and is not recorded today, so a replay over it goes another way. From S1 on: stored before it is applied, applied again in every replay, listed as an event in `/api/series`, only for the owner. The interface never calls it.

## 4. The line (S2)

### `GET /api/line/{world}/{id}`
S2. The parents of one body, step by step, back to where the record ends.
Query: `follow` = `first` (default) or `second`; `from_step` from 0 (default 0); `limit` 1 to 512 (default 128); `world_key`.
```json
{"world": 0, "world_key": "934ad6cd6a719704", "tick": 9000, "id": 5300, "follow": "first", "record_from_tick": 0, "steps_back": 20,
 "generation": 36, "births": {"with_two_parents": 1701, "total": 5481}, "portraits_from_tick": 0,
 "steps": [{"step": 0, "id": 5300, "birth_tick": 8864, "generation": 36, "genome_hash": "a1d440fae23c1391", "birth_genes": "recorded", "parent": 2513, "second_parent": 5106,
            "copies": [{"tick": 8192, "state": "awake", "cell": 16, "nodes": 9, "portrait": true}]}],
 "next_step": null,
 "end": {"kind": "founder", "id": 2, "tick": 0, "generation": 0, "founders": 16, "missing_id": null}}
```
- `steps[0]` is the asked body. With `follow=second` each step goes to the second parent where there is one, else to the first.
- `copies`: the stored copies in which this body stands for the line: those from its birth until just before the birth of the next younger step, and for the asked body all copies while it lived. So each stored copy between the end of the line and now has exactly one member. `state` is `awake` or `dormant`; `nodes` is null when dormant ("Dormant here. There is no body to show.").
- `genome_hash` is the hash of the genes **at birth**, and `birth_genes` says how the server knows them. A virus can change the genes of a body while it lives.

| `birth_genes` | Meaning | `genome_hash` |
|---|---|---|
| `recorded` | the record has its birth | the genes at birth |
| `first_copy` | it was there before the record began, and no virus had changed its genes by then | the genes in the first copy, which are those at birth |
| `unknown` | it was there before the record began, and a virus had changed its genes already | null: nobody knows the genes at birth |

The page writes for `unknown`: "A virus changed its genes before the record began, so the genes at birth are not known." (`GENES_UNKNOWN` in the types).
- `portrait` says whether `/api/portrait` has that body. `portraits_from_tick` is the first copy with bodies, null when there is none: "Bodies were not stored before tick {t}."
- `births` counts all births of this world's record: "{94} % of births here have two."
- `steps_back` counts over all pages. It is usually smaller than `generation`, because a generation is one more than that of the *older* side.
- `next_step` is the `from_step` of the next page; `end` is null until the last page.

| `end.kind` | When | Filled |
|---|---|---|
| `founder` | a cell placed by people at tick 0 | `founders` = how many were placed; `tick` 0 |
| `record_cut` | the next parent has no row, because the record starts at `record_from_tick` | `missing_id` = that parent |
| `vent_cell` | a cell that formed at a vent | `tick` = when |

Refusals: `unknown_world`, `not_on_record` (also for a body without a row), `not_recorded` (prepared world), `world_restarted`, `bad_parameter`, `record_offline`.
Cost: reader. One look-up by id for each step and an index on `(world, id)`; the number of births is kept, not counted. Never on the simulation thread.

### `GET /api/fate/{world}/{id}`
S2. What became of a body, for every id on record. Query: `world_key`.
```json
{"world": 0, "world_key": "934ad6cd6a719704", "tick": 9000, "id": 196, "state": "dead", "birth_tick": 1920, "generation": 4,
 "genome_hash": "21ff0c5a8fe23d5e", "birth_genes": "recorded", "parent": 87, "second_parent": null, "cell": 206, "dormant_since_tick": null,
 "death": {"tick": 8912, "cause": "senescence"}, "descendants": {"living": 1863, "dormant": 0, "at_tick": 9000}, "line_ended": false}
```
- `state`: `awake`, `dormant` or `dead`. `dormant_since_tick` is filled only for a dormant body, `death` only for a dead one. `cell` is where it is or where it died.
- `cause`: `atp_starvation`, `thermal`, `hypoxia`, `desiccation`, `mechanical`, `predation`, `viral_lysis`, `senescence`, `toxin`, `radiation`, `autoimmune`, or `not_recorded` with `tick` null for a death from before S2. `CAUSE_WORDS` has the words, `fateWords` the sentences.
- `genome_hash` and `birth_genes` are as in the line: the genes at birth, null only when `birth_genes` is `unknown`.
- `descendants` counts through **both** parents, at `at_tick`: the newest series row (every 2,048 ticks), so it can be older than `tick`.
- `line_ended` is true when it is dead and nobody is left, awake or dormant.

Refusals: as for the line.
Cost: reader. Descendants: one pass over the births after this one, kept for the row's tick. Never on the simulation thread.

### `GET /api/portrait/{world}/{tick}/{id}`
S2. The body of an organism as it was in a stored copy. `tick` must be the tick of a copy.
```json
{"world": 0, "world_key": "211fa1650a6f6237", "tick": 40960, "id": 88871, "state": "awake", "cell": 94, "generation": 89,
 "genome_hash": "86b2996795428cb7", "birth_genes": "recorded", "pigment_nm": 660, "nodes": 11,
 "body": {"length_mm": 55.31, "parts": [{"at_mm": [0, 0, 0], "radius_mm": 5.4, "parent": null, "tissue": [0.512, 0.05, 0.055, 0.041, 0, 0.286, 0, 0.056]}]}}
```
- `body` is the shape it grew, not how it was bent at that tick. `at_mm` starts at its first part; the first two numbers are level and the third is up. `parent` is a place in `parts`. `tissue` has eight shares in the order of `TISSUES` in `model/types.ts`. Round to 0.01 mm and 0.001.
- Dormant: `state` `dormant`, `nodes` and `body` null.
- Here `genome_hash` is that of the genes the body **had in this copy**, never null: a virus may have changed them since its birth. `birth_genes` says what is known of those at birth, as in the line.

Refusals: `no_copy` with the nearest tick, `body_not_stored`, `not_on_record` (not in that copy), `unknown_world`, `not_recorded`.
Cost: reader, one row. Bodies are written with the stored copy, by the thread that compresses it. They stay when the full copy is deleted.

## 5. The world through time (S3)

### `GET /api/status/{world}`
S3. Query: `world_key`. Cost: view. Ask at most every 5 s; the streams carry the tick.
```json
{"world": 0, "world_key": "211fa1650a6f6237", "tick": 40960, "name": "canonical", "kind": "main", "state": "running", "stopped_reason": null,
 "seed": 20261224, "started_utc": "2026-12-24T16:43:52Z", "record_from_tick": 40000, "founders": 16, "living": 8192, "dormant": 51315,
 "births": 91405, "deaths": 31914, "vent_cells": 0, "caps": {"living": 8192, "dormant": 65536}, "ticks_per_s": 14.62,
 "copy_every_ticks": 8192, "newest_copy_tick": 40960, "next_copy_tick": 49152, "log": "open", "record": "open"}
```
- `kind`: `main`, `copy` or `prepared`. `state`: `running`, `paused` or `stopped` with `stopped_reason` in plain words.
- `births`, `deaths` and `vent_cells` count from tick 0 of the world, also when the record starts later. `founders` is `living + dormant + deaths - births - vent_cells`, so it is also known for a continued world. Null for a prepared world.
- Limit reached: `living` or `dormant` within 0.1 % of `caps` (`atCap`).
- Empty: `living` 0 with `dormant` above 0 ("Nothing is awake"), or both 0 ("Nothing is alive here").
- `ticks_per_s` is measured over the last minute: null in the first minute, 0 when paused or stopped.
- `next_copy_tick` is null for a stopped or prepared world.
- `log`: `open` or `offline`. Offline: Keep and Ask say so; a watch can be taken but is not counted.
- `record`: the same for the family record. Offline: the addresses that need it answer `record_offline`. Both come back by themselves, also without a visitor.
- World restarted: `world_key` differs from the one the browser kept. World gone: 404 `unknown_world`.

### `GET /api/about`
S3. Cost: built once at the start, about 60 kB. No parameters.
```json
{"engine_commit": "89dd04166a0dca1661092fdbf4f7d7a3548350e7", "engine_changed": false, "program_blake3": "2457…", "engine_format": 15,
 "physics": "v21-r2", "wire_version": 2,
 "checks": {"passed": 68, "failed": 9, "open": 1, "gates_blake3": "b04c…", "engine_commit": null,
            "items": [{"gate": 1, "name": "Purcell scallop Stokes vs inertial ablation", "standing": "pass", "evidence": "mechanisms.json"}]},
 "scales": [{"key": "radius_m", "label": "Planet radius", "value": 80, "unit": "m", "meaning": "Earth's is 6,371 km. The planet is small on purpose."}],
 "limits": [{"key": "living", "label": "Bodies awake at once", "value": 8192, "unit": "bodies", "meaning": "Set by the computer, not by the planet."}],
 "figures": [{"key": "living", "label": "Living", "unit": "bodies", "counted": "Bodies that are awake: they feed, move and can have offspring.",
              "not": "Not everyone alive. …", "computed": {"file": "sim-life/src/lib.rs", "function": "Life::metrics"}, "check": null,
              "source": "/api/status/{world}", "limits": ["living"], "scales": []}]}
```
- `engine_commit` is null when the program was built outside git and without `GENESIS_COMMIT`. The page then writes: "This program does not know the commit it was built from." A made-up value would be wrong.
- `engine_changed`: the program was built from files that differ from the commit. `physics` is the name of the settings profile.
- `checks` comes from `verification/report/subsystems.json`; `standing` is `pass`, `fail` or `open` ("unverified" there). `checks.engine_commit` is null while that report does not name the engine it ran on. The page then writes: "The report does not say which version of the engine these checks ran on."
- `figures` comes from `world-server/src/figures.json` and must have one entry for **every** key of `FIGURE_KEYS` in the types. The page reads no key it does not know there, so both are changed together. `check` is the `name` of an item, or null for "No check covers this number yet." `source` is an address with {world}, {tick}, {id} or {cell} to fill in. `limits` and `scales` name entries of the two lists above.

### `GET /api/series/{world}`
S3. One row every 2,048 ticks, and one for the first tick of the record.
Query: `from` (tick, default: start of the record), `limit` 1 to 2048 (default 1024), `world_key`.
```json
{"world": 0, "world_key": "211fa1650a6f6237", "tick": 98304, "record_from_tick": 40000, "every_ticks": 2048,
 "rows": [{"tick": 40960, "living": 8192, "dormant": 51315, "births": 3800, "deaths": 904, "nodes_max": 32, "nodes_median": 5,
           "largest_family_share": 0.0051, "temperature_k": 288.356, "sea_level_m": 0.0124}],
 "next_from": null, "events": [{"kind": "great_eruption", "tick": 40001, "cell": 0, "by_people": true}]}
```
- `births` and `deaths` count since the row before, null in the first row. `nodes_max` and `nodes_median` are parts in one awake body. `largest_family_share` is that of `/api/shares`. Null where a row was stored before the server recorded it.
- Rows stand at multiples of 2,048, so two worlds have rows at the same ticks.
- `events` lists all events of the world on every page: `impact`, `great_eruption`, `virus_released`, `less_light`, `field_probe`. `cell` is null for the whole planet. An empty list: "No impact or great eruption is recorded in this world." Ice ages are in no list: the engine has no such event and nothing looks for one, so the page must not say that there was none.

Refusals: `unknown_world`, `not_recorded` (prepared world), `world_restarted`, `tick_ahead`, `bad_parameter`.
Cost: reader. The row is counted on the thread that writes the globe frame. Never on the simulation thread.

### `GET /api/since/{world}`
S3. What happened since a visitor was last here.
Query: `tick` (needed), `world_key` (needed), `ids` up to 16 ids with commas (what this browser kept or followed).
```json
{"world": 0, "world_key": "934ad6cd6a719704", "tick": 9000, "from_tick": 8192, "born": 1100, "died": 502,
 "causes": [{"cause": "atp_starvation", "count": 430}],
 "then": {"total": 3685, "row_tick": 8192, "living": 3685, "dormant": 0, "nodes_median": 1},
 "now": {"total": 4283, "row_tick": 8192, "living": 3685, "dormant": 0, "nodes_median": 1},
 "survivors": {"left": 3194, "lines": [{"id": 4075, "itself": true, "now": 31}]},
 "followed": [{"id": 2442, "state": "dead", "changed": true, "woke_between": null, "death": {"tick": 8200, "cause": "atp_starvation"},
               "descendants": {"living": 0, "dormant": 0, "at_tick": 9000}, "line_ended": true}]}
```
- `total` counts awake and dormant exactly at `from_tick` and at `tick`; `then.total + born - died = now.total`. `living`, `dormant` and `nodes_median` are those of the newest series row that is not later, at `row_tick`.
- `causes` is sorted, largest first, and adds up to `died`.
- `survivors.left`: of the `then.total` who were here, how many are still here or have a descendant here, **through both parents**. `lines` names at most 256 of them for the drawing, most descendants first; `itself` says whether the body is still here, `now` counts its descendants now.
- `followed` has one entry for each asked id on record, in the asked order. `changed` is true when it died, woke, fell dormant or lost its last descendant in between.
- `woke_between` is two ticks `[x, y]` when the body is awake now and woke since the visit, else null. Who is awake is looked at only every 64 ticks: `x` is the last look at which it was dormant, `y` the first at which it was awake. The page writes: "It woke between tick {x} and tick {y}." `x` can lie up to 63 ticks before the visit; `changed` is true then too, because the server cannot rule out that it woke after it.
- No time passed: `born` and `died` 0. "Little changed" is decided by `littleChanged`, which never says so when both rows are the same row.

Refusals: `world_restarted` (`values`: `date`, `started_utc`, `world_key`), `before_record`, `deaths_not_recorded` with the first tick that is known, `tick_ahead`, `bad_parameter`, `not_recorded`.
Cost: reader, up to a second for a long absence; one at a time, and the answer is kept for 60 s for the same question. Never on the simulation thread.

### `GET /api/shares/{world}`
S3. Families: the share of living bodies by their ancestor at the first tick of the record.
Query: `from` (tick), `limit` 1 to 2048 (default 1024), `world_key`.
```json
{"world": 0, "world_key": "934ad6cd6a719704", "tick": 8192, "base_tick": 0, "base_count": 16, "base_is_founders": true, "base_left": 11,
 "families": [{"id": 2, "founder_number": 2}], "rows": [{"tick": 8192, "living": 3685, "shares": [0.5487], "others": 0.4513}], "next_from": null}
```
- By **first parent** only; the sheet says so.
- `families`: at most 7, those with the largest share added up over all rows, largest first, the same on every page. `shares` has one value for each family in that order. `others` is everybody else. Together they are 1.
- `base_is_founders` is false for a continued world. Then `base_count` is everyone awake or dormant in the start copy, `founder_number` is null, and the sentence about first cells is not shown.
- `base_left`: how many of the ancestors still have a living descendant, or live.

Refusals and cost: as for the series. The ancestor of a newborn is that of its first parent, so a row costs one look-up for each birth.

### `GET /api/prepared`
S3. The prepared worlds and what is missing. Cost: files, read once at the start.
```json
{"items": [{"name": "lip-eruption", "label": "Eruption", "sentence": "This is a prepared world. People started an eruption here at tick 200,001 to see what follows.",
            "state": "old_format", "missing": "The stored file has an old format. It must be made again with today's physics.",
            "seed": 20261126, "tick": 202304, "certified": false}],
 "open_world": null}
```
`state`: `ready`, `open`, `missing` or `old_format`. All seven files are `old_format` today. `missing` is null when it can be opened. `open_world` is 999 or null. Open one with `POST /api/qa/activate/{name}`.

## 6. The people log (S4)

Everything here lives in `people.sqlite`, apart from the world's history, so the history hash does not change. No request waits for the simulation thread; what the log needs from the world it reads from the view or the record.

**Limits.** One browser must not fill the log for all others.

| What | One browser | All together | Refusal |
|---|---|---|---|
| entries in a minute | 30 | 60 | `log_busy` |
| looks among these | 12 | 40 | `log_busy` |
| looks in a day | 600 | no limit | none: 200 with `stored: false` |
| watches open at the same time | 4 | 32 | `try_again` with the seconds until one of them is free |
| in a UTC day | 40 watches, 20 specimens, 20 notes, 10 predictions, 2 plans | no limit | `limit_watches` and so on |

An **answer** to an open watch is refused by none of these limits, and it frees the place of its watch at once. Bodies of requests have up to 4,096 bytes (`too_large`). `name` and `signed` up to 40 characters, `text` up to 280; empty text means none. Line breaks, control characters and signs that nobody can see become spaces; signs that join letters or emoji stay.

**Words.** Wherever a person's words appear, they have this shape, and the page shows them in the colour and type of a person:
```json
{"state": "waiting", "name": "Grey fan", "text": "Six parts in a ring.", "signed": "J."}
```
`none`: nothing was written. `waiting`: only the writer gets the words, others get null. `shown`: everybody. `hidden` and `deleted`: nobody; the entry and its hash stay. New words wait. The writer sees: "Waiting for the owner to read it. It is stored."

**Rows and hashes.** The table is that of the plan: `entry(seq, utc, kind, world_key, tick, cell, organism, body, text_hash, author, prev, hash)`.
- `body` is stored as text: JSON with sorted keys, no spaces, UTF-8. It is hashed as that text, never written anew.
- `hash` = BLAKE3 of the 32 bytes of `prev`, followed by the row as JSON (sorted keys, no spaces, UTF-8) with every column but `hash`. Blobs are lower-case hex, empty columns null.
- The first `prev` is BLAKE3 of the text `genesis log 1`.
- `text_hash` = BLAKE3 of the 16 bytes of the salt, followed by `{"name":…,"signed":…,"text":…}` in the same form. Null when nothing was written.
- `log_rows.vector.json` among the examples has rows, words, keys and hashes to test an implementation against.
- `author` is never given out: it would tie together everything one browser wrote. Answers say `mine` instead. A look has no author at all, not even in the file.

**The secret of the day.** The body of a watch is drawn by lot. If the lot followed from public numbers alone, a program could wait for the moment at which it gets the body it wants. So a secret goes into it, one for each UTC day:
1. Before the first draw of a day the server makes a secret from the random source of its computer. It is a text of 64 hex digits. An entry of the kind `lot` puts its hash into the log: `secret_hash` = BLAKE3 of that text.
2. For the draw in log entry `seq` at tick `tick`, `value` is the first 16 hex digits of BLAKE3 of the text `{secret}|{seq}|{tick}`, with both numbers in decimals. `index` = `value` modulo `candidates`, counted from 0 among the awake bodies of that tick (of that `cell`) by rising id.
3. The `lot` entry of the next day has the old secret in `ended`. It is written soon after midnight UTC, or, when no server ran then, as soon as one runs again and before anything is drawn. The secret survives a restart.

What anybody can check:
- **A day that is over:** the secret fits the hash that was in the log before the first draw, and every `value` and `index` of that day follows from it. `scripts/check_log.py` and `/api/log/check` do this for all such days. Which body stood at that place needs the world at that tick.
- **The day that is not over yet:** nobody outside the server can check a draw. Whoever runs the server could know the secret and work out a draw beforehand. The page says so in the method sheet of `watch_counts`.
- A secret can be lost, for example with a damaged file. Then `ended.secret` is null, and the draws of that day can never be checked. No other secret is put in its place.
- Draws from before there were secrets have no `secret_seq`.

### `POST /api/looks`
S4. A place was looked at: nearer than 3 m for 3 s after a human action. Body `{"world": 0, "world_key": "…", "visit": "5b1f0c7e2a9d4438", "cell": 951}`. `visit` is 16 random hex digits for one page load. Scripted browsers never send this.
```json
{"world_key": "211fa1650a6f6237", "cell": 951, "stored": true, "visits": 4}
```
`stored` is false (status 200) when this visit had already looked here, or when this browser has looked 600 times today. Else status 201.
Refusals: `world_restarted`, `log_busy`, `log_offline`, `not_recorded` (prepared world), `bad_parameter`, `other_origin`. Cost: one insert.

### `GET /api/looks/{world}`
S4. Cost: one grouped read, kept for 10 s. "A place nobody has looked at" is the page's choice: the place with most awake bodies in its own census and 0 here.
```json
{"world": 0, "world_key": "211fa1650a6f6237", "tick": 40960, "log_began_utc": "2026-12-25T00:05:01Z", "visits": [0]}
```
`visits` has one count for each of the 2,562 places.

### `GET /api/looks/{world}/{cell}`
S4.
```json
{"world": 0, "world_key": "211fa1650a6f6237", "tick": 40960, "log_began_utc": "2026-12-25T00:05:01Z", "cell": 1855, "visits": 0, "last_utc": null}
```
`visits` 0: "Nobody has looked at this place since visits were first counted, on {date}." Ask before the page stores its own look.

### `POST /api/watches`
S4. Opens a watch: the server draws a body and stores that it did. Body `{"request_id": "…", "world": 0, "world_key": "…", "cell": null}`; with a `cell` it draws among the bodies of that place.
```json
{"seq": 464, "number": 17, "world": 0, "world_key": "211fa1650a6f6237", "organism": 88938, "cell": 0, "watch_ticks": 256, "begin_by_tick": 41984, "begin_from_tick": 40960,
 "draw": {"seq": 464, "tick": 40960, "value": "611ba1265961571a", "candidates": 8192, "index": 5914, "cell": null, "secret_seq": 1, "secret_hash": "327b…"}}
```
- `draw` follows from the secret of the day, as above. `secret_seq` is the entry with its hash, `secret_hash` that hash. The page may say that anybody can check the draw **once the day is over**, and not before.
- `number` is "Watch {212}"; `seq` is the log entry.
- `begin_from_tick` is the first tick whose way is measured, and so **the least `from_tick`** of the answer. The picture a visitor sees can be a frame older. The server answers only when its own picture has reached this tick, at most 4 s later, so a page that waits for the next picture after the answer is safe. Null: the body was not awake any more, so there is nothing to watch; the page answers `not_finished` or draws again.
- The server stores the way of this body for 256 ticks from wherever the page begins, so it records from now until `begin_by_tick` + 256 (1,024 ticks to get there).
- A watch that gets no answer within 30 minutes counts as not finished.

Refusals: `world_paused`, `nobody_awake`, `limit_watches`, `log_offline`, `log_busy`, `world_restarted`, `not_recorded`, `other_origin`.
Cost: view and one insert. Following a body copies its position and two speeds each tick, at most 32 watches at a time and 4 of one browser (then `try_again`).

### `POST /api/watch/{seq}/answer`
S4. Body `{"request_id": "…", "answer": "moved_by_itself", "from_tick": 40960, "to_tick": null, "text": ""}`.
`answer`: `moved_by_itself` (1), `water_carried_it` (2), `did_not_move` (3), `could_not_tell` (4), `died`, `not_finished`. `from_tick` is the tick at which the watch began, not before `begin_from_tick`: with an earlier one the answer is stored, but `measured` is null. `to_tick` is needed for `died` and `not_finished`; else it is `from_tick` + 256. A watch that was left before it began has neither: both are null, with `not_finished`. A page that is left sends `not_finished` with `keepalive`. `died` is accepted only when the record says so.
```json
{"seq": 465, "opened_seq": 464, "number": 17, "organism": 88938, "from_tick": 40960, "to_tick": 41216, "answer": "moved_by_itself",
 "measured": {"own_mm": 0.0, "water_mm": 78.7, "rose_mm": -972.16, "every_ticks": 4, "body_path_mm": [[0, 0, 0]], "water_path_mm": [[0, 0, 0]]},
 "disagree": true, "late": false,
 "counts": {"moved_by_itself": 1, "water_carried_it": 118, "did_not_move": 61, "could_not_tell": 20, "died": 3, "not_finished": 9},
 "counts_by_lot": {"moved_by_itself": 1, "water_carried_it": 104, "did_not_move": 52, "could_not_tell": 16, "died": 3, "not_finished": 7}}
```
- `own_mm` adds up own speed over the ticks, `water_mm` the drift with the water. **The engine measures both level only.** Sinking and rising are in neither, so `rose_mm` gives the change of height: above zero it rose, below zero it sank. In the example, a real body of the record, nearly all of the motion is sinking: 972 mm down in 8 s, 79 mm with the water, nothing by its own force. So the page must not write that the water carried it that far. It adds: "It sank {972} mm." or "It rose {n} mm." when that is 1 mm or more. The paths have the same length: one point every 4 ticks, millimetres east, north and up from the start. `water_path_mm` is where a drop of water from the same start would have gone.
- `measured` is null for `not_finished`, or when the server could not follow the body.
- `disagree`: yes from the person and `own_mm` under 1, or "carried" or "did not move" and `own_mm` of 1 or more. Null when nothing was measured: then there is nothing to compare.
- `late`: the answer came more than 30 minutes after the watch was opened. It is stored, but its watch stays counted as `not_finished`, because a number that was given out does not change later. The page says that it came too late to count.
- `counts` are those of this world, with this answer. `counts_by_lot` has only the watches whose body was drawn from **all** that were awake, and each body once. The limit holds for these alone and is computed from nothing else: `watchLimit(watchesThatTell(counts_by_lot))`, shown only when their `moved_by_itself` is 0 and at least 30 of them tell. When `counts_by_lot` is null, no limit is shown.

Refusals: `no_such_entry`, `not_your_watch`, `already_answered`, `bad_parameter` (ticks outside the watch), `log_offline`, `log_busy`, `too_large`. An answer is never refused by the daily limit.
Cost: one insert and a sum over 256 rows.

### `GET /api/watches/{world}`
S4. Query: `days` 1 to 366 (default 30). Also feeds the second chart of the question.
```json
{"world": 0, "world_key": "211fa1650a6f6237", "tick": 40960,
 "counts": {"moved_by_itself": 0, "water_carried_it": 118, "did_not_move": 61, "could_not_tell": 20, "died": 3, "not_finished": 9},
 "counts_by_lot": {"moved_by_itself": 0, "water_carried_it": 104, "did_not_move": 52, "could_not_tell": 16, "died": 3, "not_finished": 7},
 "days": [{"day_utc": "2026-12-25",
           "counts": {"moved_by_itself": 0, "water_carried_it": 68, "did_not_move": 41, "could_not_tell": 20, "died": 3, "not_finished": 5},
           "counts_by_lot": {"moved_by_itself": 0, "water_carried_it": 60, "did_not_move": 35, "could_not_tell": 16, "died": 3, "not_finished": 4}}]}
```
`counts` and `counts_by_lot` are as in the answer to a watch, here for all watches of this world and for each day. A body that was drawn several times is in `counts_by_lot` once, on one day, with the answer that comes first in the list `moved_by_itself`, `water_carried_it`, `did_not_move`, `could_not_tell`, `died`, `not_finished`: a movement that one person saw is not lost. Days without a watch are left out. Empty: all counts 0, `days` empty.

### `POST /api/specimens`
S4. Keep. Body `{"request_id": "…", "world": 0, "world_key": "…", "organism": 88871, "name": "", "text": "", "signed": ""}`. The server copies genes, body, place and parents from the view and checks the gene hash against the birth record.
```json
{"seq": 466, "number": 1, "world_key": "211fa1650a6f6237", "organism": 88871, "tick": 40960, "state": "awake", "genome_hash": "86b2996795428cb7",
 "digest": "cb03…", "genes_match": true, "genes_changed_since_birth": false, "birth_genes": "recorded",
 "words": {"state": "waiting", "name": "Grey fan", "text": "Six parts in a ring.", "signed": "J."}}
```
- The genes that are kept are those of **now**, and `genome_hash` is their hash. A virus can have changed them since the birth: that is no fault. Then `genes_changed_since_birth` is true, and `genes_match` says whether they are still, or again, those of the birth. It is null when `birth_genes` is `unknown`, because then nobody knows them; `birth_genes` is as in the line. `geneWords` has the sentence for each case.
- `genes_do_not_match` is left for genes that differ although no virus changed them.

A dormant body can be kept; it has genes and no body. Each body is kept once: 409 `already_kept` with its number.
Refusals: `died_before_keep` with the tick, `deaths_not_recorded` with `from_tick` (it is gone, and it died at a time from which no deaths are on record), `not_on_record`, `genes_do_not_match` (the server then writes a `correction` entry itself), `already_kept`, `limit_specimens`, `world_restarted`, `too_large`, `bad_parameter`, `log_offline`, `log_busy`, `other_origin`.
Cost: view, one hash, two inserts.

### `GET /api/specimens`
S4. The collection. Query: `before` (number), `limit` 1 to 48 (default 24), `line_ended` = `true` for that filter, `world_key` for one world only.
```json
{"total": 2, "items": [{"number": 2, "seq": 467, "utc": "2026-12-25T12:05:00Z", "world_key": "211fa1650a6f6237", "world_runs": true, "tick": 40000,
   "organism": 67303, "cell": 2058, "generation": 47, "genome_hash": "85bbfc9eebae9077", "digest": "f07d…", "pigment_nm": 684,
   "words": {"state": "none", "name": null, "text": null, "signed": null},
   "body": {"length_mm": 42.39, "parts": [{"at_mm": [0, 0, 0], "radius_mm": 5, "parent": null, "tissue": [0.618, 0.06, 0, 0, 0, 0.322, 0, 0]}]},
   "status": {"state": "dead", "living": 0, "dormant": 0, "at_tick": 40960, "line_ended": true}}],
 "next_before": null}
```
`body` is that of `/api/portrait`, null for a dormant one. `status` is counted at each stored copy and kept; null before the first copy after it was kept. `world_runs` false: the status is the last one before that world ended. Empty: "Nothing has been kept yet."
Cost: reader of the log.

### `GET /api/specimen/{number}`
S4. The download, with `Content-Disposition: attachment`.
```json
{"format": "genesis specimen 1", "number": 1, "seq": 466, "utc": "2026-12-25T12:03:00Z", "world_key": "211fa1650a6f6237", "seed": 20261224,
 "engine_commit": "89dd04166a0dca1661092fdbf4f7d7a3548350e7", "engine_format": 15, "tick": 40960, "organism": 88871, "parent": 86740,
 "second_parent": 87122, "birth_tick": 40392, "generation": 89, "cell": 94, "state": "awake", "genome_hash": "86b2996795428cb7", "digest": "cb03…",
 "genes_changed_since_birth": false,
 "genome": {"pigment_nm": 660, "plan_horizon": 0, "self_tag": "a54ff53a5f1d36f1", "surface_tags": ["6a09e667f3bcc908"],
            "loci": [{"innovation": 1, "weights": [0], "neural_cis": [[0], [0]], "neural_flip_mask": 0}]},
 "body": {"length_mm": 55.31, "parts": [{"at_mm": [0, 0, 0], "radius_mm": 5.4, "parent": null, "tissue": [0.512, 0.05, 0.055, 0.041, 0, 0.286, 0, 0.056]}]},
 "words": {"state": "waiting", "name": null, "text": null, "signed": null}}
```
`digest` = BLAKE3 of this object without `number`, `seq`, `utc`, `digest` and `words`, as JSON with sorted keys and no spaces. The stored bytes are what is hashed and sent. `engine_commit` is null when the program did not know it. `genes_changed_since_birth` is as at Keep. Refusals: `no_such_specimen`, `log_offline`.

### `POST /api/notes`
S4. Body `{"request_id": "…", "world": 0, "world_key": "…", "tick": 40960, "cell": 951, "organism": null, "about_seq": null, "text": "…", "signed": ""}`. `text` must not be empty.
```json
{"seq": 468, "utc": "2026-12-25T12:07:00Z", "words": {"state": "waiting", "name": null, "text": "Many of them hold on.", "signed": null}}
```
Refusals: `limit_notes`, `no_such_entry` (for `about_seq`), `bad_parameter`, `too_large`, `world_restarted`, `log_offline`, `log_busy`, `other_origin`.

### `GET /api/log`
S4. Newest first. Query: `before` (log number), `limit` 1 to 200 (default 50), `kind` one or more with commas, `world_key` for one world only.
```json
{"log_began_utc": "2026-12-25T00:05:01Z", "total": 477,
 "entries": [{"seq": 469, "utc": "2026-12-25T12:09:00Z", "kind": "note", "world_key": "211fa1650a6f6237", "tick": 40960, "cell": 951, "organism": null,
              "mine": false, "words": {"state": "shown", "name": null, "text": "I counted eleven.", "signed": "Mira"},
              "text_hash": "5c1e…", "prev": "1ee1…", "hash": "9aba…", "data": {"about_seq": 468}}],
 "look_days": [{"day_utc": "2026-12-25", "looks": 447, "places": 231}], "next_before": 413}
```
Looks are left out unless `kind` asks for them; `look_days` groups them for the days from the newest to the oldest entry of the page. `total` counts all entries, looks too. Empty: "The log is empty. The first entry could be yours." A server that runs is never empty for long: its first entry is the secret of the day. So where all entries are of the kind `lot` the page shows them and says: "Nobody has written in this log yet. The first words could be yours." An entry `lot` is about no world: `world_key`, `tick`, `cell` and `organism` are null. `data` depends on `kind`:

| `kind` | `data` |
|---|---|
| `lot` | `day_utc`, `secret_hash`, `ended`: null in the first one, else `seq`, `day_utc` and `secret` of the day before (`secret` null when it was lost) |
| `look` | nothing |
| `watch` | `number`, `stage` (`opened`, `answered`), `opened_seq`, `answer`, `from_tick`, `to_tick`, `own_mm`, `water_mm`, `rose_mm`, `disagree`, `late`, `track` (BLAKE3 of the stored way), `candidates`, `drawn_in_cell` (null: from all that were awake), `secret_seq`, `value`, `index`. An `opened` entry has null in all from `opened_seq` to `track`, an `answered` one in all from `candidates` on. `own_mm`, `water_mm`, `rose_mm`, `disagree` and `track` are null too when nothing was measured. |
| `specimen` | `number`, `genome_hash`, `digest` |
| `note` | `about_seq` |
| `prediction` | `measure`, `base_tick`, `base_value`, `at_tick`, `direction` (null for others until the outcome, or until the reader has sealed their own) |
| `outcome` | `measure`, `base_tick`, `base_value`, `at_tick`, `value`, `happened`, `expected_it`, `predictions`, `stopped_tick` (filled when the world ended first; then `value` and `happened` are null) |
| `plan` | `change`, `from_tick`, `run_ticks`, `measure`, `direction`, `dice_runs` |
| `result` | `plan_seq`, `verdict`, `stopped_tick`, `stopped_reason` |
| `test` | `test`, `speed_over_drift`, `steering_gain_mm`, `bodies`, `group_rule`, `reached_both` |
| `correction` | `about_seq` (null when it is about the program), `text` |

Refusals: `log_offline`, `bad_parameter`. Cost: reader of the log.

### `GET /api/entry/{seq}`
S4. One entry, as in the list: `{"entry": {…}}`. Refusals: `no_such_entry`, `log_offline`.

### `GET /api/log/check`
S4. The server computes the whole chain again.
```json
{"entries": 477, "checked_utc": "2026-12-25T18:41:00Z", "holds": true, "first_bad_seq": null, "newest_hash": "22a4…",
 "draws": {"checked": 0, "waiting": 17, "lost": 0}}
```
`first_bad_seq` names the first entry that does not fit, also one whose draw does not follow from the secret of its day. `draws`: how many draws of finished days were repeated and are right (`checked`), how many are of a day that is not over (`waiting`), and how many can never be checked because their secret is lost. Cost: a pass over the log on a blocking thread, one at a time, kept for 60 s (`checked_utc` says when).

### `GET /api/mine`
S4. Everything this browser wrote, by the key in the header: `exported_utc` and `entries` in the shape of the log, oldest first, no paging. Offered as a download. **Looks are not in it**: nothing says who looked, so the page must not promise them. An unknown key gets an empty list.

### `POST /api/mine/delete_words`
S4. No body. Deletes the words (not the entries) of this browser: `{"deleted": 3, "cleared": true}`. The hashes stay, so the chain still holds. `cleared` false: somebody read the log at that moment, so the words are gone from every answer but still in the journal of the file on the disk. The server removes them there as soon as the reader ends. It cannot be undone, and the page asks before it sends this.

### `GET /api/owner/waiting`
S4, owner. Words that wait. Query: `before`, `limit` 1 to 200 (default 50).
```json
{"total": 3, "items": [{"seq": 468, "utc": "2026-12-25T12:07:00Z", "kind": "note",
  "words": {"state": "waiting", "name": null, "text": "Many of them hold on.", "signed": null}}], "next_before": null,
 "log": {"entries": 477, "newest_hash": "22a4…"}}
```
`log` is for the owner to note down. A log whose end was cut off still holds in itself; only an old hash that is not in it any more shows the cut (`scripts/check_log.py --contains`).

### `POST /api/owner/words`
S4, owner. Body `{"seq": 468, "action": "show"}` with `show`, `hide` or `delete`. Answers `{"seq": 468, "state": "shown", "cleared": null}`; `cleared` is as in `/api/mine/delete_words`, and null for `show` and `hide`. Deleted words cannot be shown again. `scripts/log_owner.py` uses these two addresses; the interface has no screen for them. Refusals: `owner_only`, `no_such_entry`, `log_offline`.

## 7. The question and what people expect (S5)

### `GET /api/question/{world}`
S5. The two bars, where this world stands, and every stored swim test. There are several hundred, about 230 kB, so the page asks only when the sheet is opened.
```json
{"world": 0, "world_key": "211fa1650a6f6237", "tick": 100352,
 "bars": {"speed_over_drift_above": 3, "steering_gain_mm_above": 0, "drift_mm_s": 5, "unchanged_since": "2026-11-26", "gates_blake3": "b04c…",
          "way": "own_settings", "way_changed_on": "2026-12-24"},
 "here": {"state": "tested", "newest_test": "20261224-100000-f15-own_settings", "next_test_tick": 114688, "every_ticks": 16384},
 "counted": {"worlds": 2, "passed": 0, "fastest": "20261224-100000-f15-own_settings"},
 "earlier_reached_both": 4,
 "tests": [{"id": "20261224-100000-f15-own_settings", "seed": 20261224, "tick": 100000, "world_key": "211fa1650a6f6237", "this_world": true,
            "engine_commit": "89dd04166a0dca1661092fdbf4f7d7a3548350e7", "engine_format": 15, "profile": "v21-r2", "mutation_rate": 0.05, "way": "own_settings",
            "speed_over_drift": 0.297, "steering_gain_mm": -0.185, "directions": {"tested": 8, "positive": 2}, "bodies": 25, "group_rule": 1,
            "reached_both": false, "counts_now": true, "not_counted": null, "repeat_of": null, "has_paths": false, "source": "w1_control/scores.jsonl"}]}
```
- `speed_over_drift` is the length of the way by its own force, divided by the time and by 5 mm/s. It is not the distance between start and end. `steering_gain_mm` is how much closer to food the bodies came with their own senses than with shuffled ones; the engine stores it in **metres**, so times 1,000.
- `directions`: the test is turned to 8 directions; in how many the gain is above 0. Null for scores from before that was done.
- `reached_both`: both numbers are above their bars in this one row. `counts_now`: tested under the present physics *and* in the present way. When false, `not_counted` says why: `older_physics`, `older_way`, `variant` (a side test: another group of bodies, brains that were set back, only some of the signals, a copy in which people set off an eruption, or a world with another mutation rate), `not_recorded`; its `text` can be shown.
- `way` is a name and never shown. Today: `own_settings` (the present one), `fixed_settings` (the older one), and the variants `variant_nerve_group`, `variant_reset_heritable`, `variant_light_only`, `variant_touched_copy`, `variant_mutation_rate`. Others may follow: the page decides by `not_counted`, never by `way`.
- `mutation_rate`: the chance that a newborn has a mutation, before ultraviolet light raises it. Null when the stored score does not name it. **It belongs to the physics.** The present physics has 0.05. A world with another rate is not one of the present physics, so its tests do not count, and its `profile` says so ("v21-r2 with mutation rate 0.2"). It is not one of an older physics either: all its other settings are those of today. So it is a `variant`, and its `text` gives both rates in words.
- `source` names the file the score was read from.
- `engine_commit`, `engine_format`, `directions` and `group_rule` are null when the stored score does not name them. Null is not a pass and not a fail.
- `group_rule` 1 is the strict one: at least 3 parts, enough muscle and nerve, and a drive. 2 to 4 are looser and used when fewer than 4 bodies fit: hollow dot, "Too few bodies fit the strict rule, so a looser one was used." Null: hollow dot, "The score does not say how the group was chosen." `bodies` 0: both values are null, listed below the chart with "No body in this world could be tested."
- `here.state`: `tested`; `not_tested_yet` ("This world has not been tested yet. The next test is at tick {t}."); `nobody_fits` (the newest test had no bodies); `not_testable` (prepared or stopped world, `next_test_tick` null).
- `next_test_tick` and `every_ticks` are both null while this server does not test its own world. Then the page writes only "This world has not been tested yet." and names no next test.
- `counted` counts worlds by seed, using only rows with `counts_now` that are no repeats. `earlier_reached_both` counts seeds with their physics that reached both numbers in rows of an **older** engine format, or of one that the score does not name. A side test or a variant of a world of today is no earlier world and is not in it.
- `repeat_of` names the test that a row repeats: the same test made again, or the same world computed once more from its beginning. A repeat is never counted. The page uses it for "here is what was done to show it was not luck".

**What the page may say.** "Nobody knows." is always true while `counted.passed` is 0. "Nothing has yet." is **not**: four earlier development worlds (steps 1m, 1n and 1o, seeds 20261126, 20261127 and 20261128, tick 200,000) reached both numbers in stored side tests, at up to 13.3 times drift. In the main test of the same four worlds the steering gain was below zero. Use:
- `earlier_reached_both` 0: "None of the {n} worlds tested has passed."
- else: "None of the {n} worlds tested under the present physics has passed. {m} earlier worlds reached both numbers in at least one stored test, under physics that is no longer used." Add "These were side tests." when every such row has the reason `variant`.
- "Fastest: {x} times drift" is always "among the worlds tested under the present physics". Print the value of `counted.fastest`; write no number into the page.

Refusals: `unknown_world`, `world_restarted`.
Cost: a small table. The test itself runs on a copy of the world, on its own thread, every 16,384 ticks, after the stored copy of that tick is written. Never on the simulation thread. Scores of earlier worlds come from `artifacts/swim_scores.jsonl`.

### `GET /api/test/{id}`
S5. "See the test": one body of one test, seen from above.
```json
{"id": "20261224-114688-f15-own_settings", "seed": 20261224, "tick": 114688, "organism": 112842, "every_ticks": 16, "food_mm": [120, 40],
 "own_senses": {"path_mm": [[0, 0]], "closer_mm": 88.2}, "shuffled": {"path_mm": [[0, 0]], "closer_mm": -31.5}}
```
The body is the one of the group with the middle gain. Paths start at 0, 0. `closer_mm` is how much closer to the food it ended. Refusals: `no_such_test`, `paths_not_stored` (every test from before S5). Cost: one row.

### `GET /api/predictions/{world}`
S5. What can be predicted now, and what was. Query: `before`, `limit` 1 to 100 (default 20), `world_key`. The browser key decides what is shown.
```json
{"world": 0, "world_key": "211fa1650a6f6237", "tick": 100352,
 "choices": [{"measure": "living", "base_tick": 98304, "base_value": 4651, "at_tick": 106496, "closes_at_tick": 105472, "open": true}],
 "sealed": [{"seq": 733, "measure": "living", "base_tick": 81920, "base_value": 5569, "at_tick": 90112, "mine": true, "direction": "fewer",
             "others": {"more": 4, "fewer": 7, "about_as_many": 2},
             "outcome": {"state": "answered", "seq": 734, "value": 4702, "happened": "fewer", "stopped_tick": null, "expected_it": 7, "predictions": 13}}],
 "next_before": null}
```
- `measure`: `living`, `dormant`, `births` (per 2,048 ticks), `nodes_max`, `largest_family_share`, `swim_speed` (`speed_over_drift` of the newest test).
- **"Than now" means the newest stored copy** (`base_tick`), the same for everyone who predicts for one `at_tick`; otherwise "{7} of {13} expected this" would add up answers to different questions. The sentence names it: "than at tick {base_tick} ({5,997})". `at_tick` is the next stored copy, for `swim_speed` the next test.
- Sealing closes 1,024 ticks before `at_tick`. `open` is false after that, or while `base_value` is null (never measured).
- `direction` is null for other people's while it is still open. `others` is null until this browser has sealed its own for the same measure and tick, or the outcome is known.
- `outcome` is null until `at_tick`. `cannot_be_answered`: the world stopped at `stopped_tick`; `value` and `happened` are null.
- About as many: within 5 % of `base_value` (`directionOf`).

Refusals: `unknown_world`, `world_restarted`, `log_offline`, `not_recorded`.

### `POST /api/predictions`
S5. Body `{"request_id": "…", "world": 0, "world_key": "…", "measure": "living", "at_tick": 106496, "direction": "fewer", "text": "", "signed": ""}`, `direction` one of `more`, `fewer`, `about_as_many`.
```json
{"seq": 801, "utc": "2026-12-25T16:00:00Z", "measure": "living", "base_tick": 98304, "base_value": 4651, "at_tick": 106496, "direction": "fewer",
 "others": {"more": 4, "fewer": 7, "about_as_many": 2}}
```
`others` leaves out this one. Refusals: `already_sealed` (one for each measure and tick), `sealing_closed`, `limit_predictions`, `bad_parameter`, `world_restarted`, `log_offline`, `log_busy`, `too_large`, `other_origin`. The outcome is written by the thread that writes the series row.

## 8. Twin experiments (S6)

Runs happen only in copies, on their own threads, started from a stored copy that a background thread loads. They do not use `POST /api/forks`. A copy is closed at its fixed end and its place is freed. The main world is never touched.

### `GET /api/plan_choices/{world}`
S6. What a plan can be made of. Only for world 0.
```json
{"world": 0, "world_key": "211fa1650a6f6237", "tick": 98304, "copies": [{"tick": 98304, "touched_tick": null}],
 "changes": [{"change": "less_light", "text": "the sun gives a quarter less light", "at_start": true}],
 "measures": ["living"], "run_ticks": [8192, 16384, 32768], "dice_runs": [3, 18], "ticks_per_s": 7.6, "plans_waiting": 1, "queue_limit": 8, "held": null}
```
- `copies`: stored copies a run can start from, newest first. `touched_tick` is the first field probe after that copy, else null; then the main world cannot be the untouched run.
- `change`: `less_light`, `impact`, `great_eruption`, `virus`. `text` completes "If …". `at_start` is true: the change begins with the first tick.
- `measures`: all but `swim_speed`. `dice_runs` 3 or 18 gives k = 4 or 19 with the untouched run.
- Cost first: runs needed × `run_ticks` / `ticks_per_s` (null before the first run: "The first run will show how long it takes.").
- `held` null, `worlds_full` or `main_world_slow`: see the plan.

### `POST /api/plans`
S6. Locks a plan and queues it. Body `{"request_id": "…", "world": 0, "world_key": "…", "change": "great_eruption", "from_tick": 40000, "run_ticks": 16384, "measure": "living", "direction": "fewer", "dice_runs": 3}`. Answers 201 with `{"plan": {…}}`.
Refusals: `main_world_touched` with the tick, `no_copy`, `queue_full`, `limit_plans`, `bad_parameter`, `world_restarted`, `log_offline`, `other_origin`.

### `GET /api/plan/{seq}`
S6. `{"plan": {…}}`:
```json
{"plan": {"seq": 812, "utc": "2026-12-25T16:10:00Z", "mine": true, "world_key": "211fa1650a6f6237", "change": "great_eruption", "from_tick": 40000,
  "run_ticks": 16384, "measure": "living", "direction": "fewer", "dice_runs": 3, "runs_needed": 4, "state": "waiting", "held": null, "before": 1,
  "ticks_done": 0, "ticks_total": 65536, "estimate_s": 8600, "result_seq": null}}
```
| `state` | Meaning |
|---|---|
| `waiting` | `before` plans go first |
| `running` | `ticks_done` of `ticks_total`; `before` null |
| `held` | `held` says why: `worlds_full` ("Three worlds are running. This plan waits."), `main_world_slow` (the main world is below three quarters of its solo speed, experiments pause), `main_world_behind` (the main world has not reached the end tick yet, so there is no untouched run) |
| `done`, `stopped` | `result_seq` names the result |

`runs_needed` leaves out dice runs that another plan from the same copy has already made. `estimate_s` is null when unknown. **No address changes a plan**: any other method on this path answers 409 `plan_locked`. Refusal: `no_such_entry`.

### `GET /api/plans/{world}`
S6. Newest first. Query: `before`, `limit` 1 to 100 (default 20). `{"total": 9, "items": [plan], "next_before": 640}`, each item as above: `seq`, `utc`, `mine`, `world_key`, `change`, `from_tick`, `run_ticks`, `measure`, `direction`, `dice_runs`, `runs_needed`, `state`, `held`, `before`, `ticks_done`, `ticks_total`, `estimate_s`, `result_seq`.

### `GET /api/result/{seq}`
S6. `seq` is the plan's `result_seq` (the log entry of the result).
```json
{"seq": 720, "plan_seq": 700, "utc": "2026-12-25T18:20:00Z", "world_key": "211fa1650a6f6237", "state": "complete", "measure": "living",
 "change": "great_eruption", "from_tick": 40000, "ticks": [40000], "untouched": [8192], "changed": [8192], "dice": [[8192]],
 "compare": {"at_tick": 55296, "untouched": 7992, "changed": 6663, "low": 7919, "high": 8021, "k": 4, "outside": true, "verdict": "hint",
             "expected": "fewer", "happened": "fewer"},
 "afterwards": [{"measure": "dormant", "untouched": 65534, "changed": 65531, "low": 64879, "high": 66189}],
 "globe_ticks": [40960], "stopped": null}
```
- `ticks` are the series rows of the run. **Every curve has one value for each of them**, null where a run did not get there, so only equal ticks can be compared. A plot refuses an answer that breaks this.
- `compare` is taken at the last common row not later than `from_tick` + `run_ticks`. `low` and `high` are the range of the untouched run and the dice runs; `k` is their number. `outside`: `changed` is outside that range.
- `verdict` follows from `k` and `outside` alone: inside `no_effect_seen`; outside with k under 19 `hint`; outside with 19 or more `clear_difference`. The odds of luck alone are 2 in k + 1.
- `expected` is what the plan said, `happened` what came out, both by the 5 % rule against `untouched`.
- `afterwards`: the other measures at the same tick, under "Looked at afterwards".
- `stopped` is null or `{"run": "changed", "tick": 48640, "reason": "…"}` with `run` `changed` or `dice`. Then `state` is `stopped`, `compare` is null, and the curves that exist are still given. It is never dropped.
- `measure` never is `swim_speed`.

Refusals: `no_result_yet`, `no_such_entry`.

### `GET /api/result/{seq}/timeline/{tick}`
S6. A stored planet of a run that is closed, for the wipe. Query: `run` = `changed` (default) or `untouched`. `tick` must be one of `globe_ticks`. The answer is that of `/api/timeline`: `tick`, `elevation_mm`, `temperature_centikelvin`, `ice_mm`, `precipitation_umol_day`, `biomass_umol`, `albedo_q`, `cloud_q`, `sea_level_m`, `dust_tau`, `sulfate_tau`. Refusals: `no_copy`, `no_such_entry`.

## 9. All refusals

`text_key`, status, `code` and the exact sentence. Words in braces are in `values`. Numbers get thousands separators in `text` and are plain numbers in `values`.

| `text_key` | Status | `code` | Text |
|---|---|---|---|
| `bad_parameter` | 400 | `bad_request` | The server does not accept {name}: {why}. |
| `tick_ahead` | 400 | `bad_request` | This world has not reached tick {tick} yet. It is at tick {now}. |
| `owner_only` | 401 | `owner_only` | Only the owner of this server can do that. |
| `other_origin` | 403 | `forbidden` | The log takes entries only from its own page. |
| `not_your_watch` | 403 | `forbidden` | This watch was opened by another browser. |
| `unknown_address` | 404 | `not_found` | There is nothing at this address. |
| `unknown_world` | 404 | `not_found` | This server has no such world. |
| `not_awake` | 404 | `not_found` | Organism {id} is not awake. |
| `not_on_record` | 404 | `not_found` | Organism {id} is not in the record of this world. |
| `not_recorded` | 404 | `not_found` | This world keeps no record of that. |
| `before_record` | 404 | `not_found` | The record of this world starts at tick {from_tick}. |
| `deaths_not_recorded` | 404 | `not_found` | Deaths are on record only from tick {from_tick}. |
| `no_copy` | 404 | `not_found` | No copy of this world was stored at tick {tick}. The nearest is tick {nearest_tick}. |
| `body_not_stored` | 404 | `not_found` | Bodies were not stored before tick {from_tick}. |
| `no_such_entry` | 404 | `not_found` | The log has no entry {seq}. |
| `no_such_specimen` | 404 | `not_found` | The collection has no specimen {number}. |
| `no_such_test` | 404 | `not_found` | There is no such swim test. |
| `paths_not_stored` | 404 | `not_found` | The paths of this test were not stored. |
| `no_result_yet` | 404 | `not_found` | Plan {seq} has no result yet. |
| `world_restarted` | 409 | `conflict` | The world you visited has ended. This is another one, started on {date}. |
| `world_paused` | 409 | `conflict` | The world is paused, so there is nothing to watch. |
| `nobody_awake` | 409 | `conflict` | Nothing is awake there at tick {tick}. |
| `already_answered` | 409 | `conflict` | This watch already has an answer. |
| `died_before_keep` | 409 | `conflict` | Too late: it died at tick {tick} and its genes were not stored. |
| `genes_do_not_match` | 409 | `conflict` | Not kept: the genes do not match the birth record. This is a fault of ours and is now in the log. |
| `already_kept` | 409 | `conflict` | Organism {id} is already in the collection, as specimen {number}. |
| `already_sealed` | 409 | `conflict` | You have already sealed what you expect for this. |
| `sealing_closed` | 409 | `conflict` | Sealing for tick {at_tick} is closed. It opens again when that tick is reached. |
| `plan_locked` | 409 | `conflict` | A locked plan cannot be changed. |
| `main_world_touched` | 409 | `conflict` | The main world was touched at tick {tick}, so it cannot serve as the untouched run. |
| `too_large` | 413 | `too_large` | This is more than {bytes} bytes. It was not stored. |
| `limit_watches` | 429 | `limit_reached` | The log takes {limit} watches a day from one browser. This one was not stored. |
| `limit_specimens` | 429 | `limit_reached` | The log takes {limit} specimens a day from one browser. This one was not stored. |
| `limit_notes` | 429 | `limit_reached` | The log takes {limit} notes a day from one browser. This one was not stored. |
| `limit_predictions` | 429 | `limit_reached` | The log takes {limit} predictions a day from one browser. This one was not stored. |
| `limit_plans` | 429 | `limit_reached` | The log takes {limit} plans a day from one browser. This one was not stored. |
| `queue_full` | 429 | `limit_reached` | {limit} plans are waiting already. This one was not stored. |
| `log_busy` | 429 | `limit_reached` | Too many entries arrived in the last minute. This one was not stored. |
| `try_again` | 429 | `limit_reached` | The server is busy with a request of this kind. Try again in {seconds} s. |
| `log_offline` | 503 | `offline` | The log does not answer. Nothing was stored. |
| `record_offline` | 503 | `offline` | The family record does not answer. |

`not_awake` also has `state`. `world_restarted` also has `started_utc` and the new `world_key`.

**No answer at all** (connection lost, or no reply within 30 s) is not a refusal: the link line says "Connection lost, trying again. The picture is from tick {t}", and Look, Keep and Ask are off with that text. The words for a sheet without its source are in the plan.

## 10. Who changes what

| Lane | Owns, alone |
|---|---|
| **S** | `world-server/src/{main,history,views}.rs`, `record.rs`, `people.rs`, `question.rs`, `lab.rs`, `figures.json`; `sim-world/src/swim.rs`; `world-server/tests/observatory.rs`; `scripts/{check_log,log_owner}.py` |
| **A** | `web-client/index.html`, `src/{main.ts,style.css}`, `src/app/*`, `src/hud/*`, `src/camera/*`, `src/net/{api,clock,census,stream}.ts`, `public/fonts/*`, `scripts/interact.mjs` |
| **B** | `src/sheets/*`, `src/sheets.css`, `src/draw/*`, `src/net/{contract,records,people,lab}.ts`, `test/sheets/*`, `scripts/sheets.mjs` |

**Between A and B.** A builds the one `Host` and reads `sheets` and `start` from `src/sheets/index.ts`. B fills it, and imports `../sheets.css` there itself. A makes the frame of a sheet (`src/hud/sheet.ts`: heading, close button, width, focus, Escape); B fills `root` and may ask the frame for another heading. Every number that opens a method sheet, in either lane, is a button with `figureAttributes`; A listens once for clicks on `[data-figure]`. The words of the card about a dormant or dead body come from `fateWords`. A sheet draws its own charts and paths; the picture draws nothing for it but what `Picture` offers.

**This file, `contract.ts`, `host.ts` and the examples are shared.** Nobody edits them alone, B included. To ask for a change:
1. Add a row to the table below, in your own branch, and commit only that: number, date, your lane, the lane that owns the answer, what you need in one sentence, and what you do until then.
2. Go on with your work as if the answer were no.
3. The lane that owns the answer writes "yes" or "no" with one reason. For a yes it changes this file, the types, the script and the examples in **one** commit, and `contract.test.ts` passes.
4. Keys may be added at any time that way. A key is never renamed, never changes its unit or meaning, and is never removed while a lane reads it.

## Requests to an owner

| No. | Date | From | To | What is needed | Until then | Answer |
|---|---|---|---|---|---|---|
| 1 | 2026-12-25 | S (S1, S2) | S (S4), B | A virus can change the genes of a living body: in a world at about tick 40,300, 6 of 1,703 sampled awake bodies with an id above 80,700 had other genes than at birth, each after one transduction; in a sample of 756 from all ids it was none. So `genes_do_not_match` at Keep is not always "a fault of ours". Compare with the genes of now, and add a key to the specimen that says whether its genes changed since its birth. | `/api/organism` gives the gene hash of now; `/api/line`, `/api/fate` and `/api/portrait` give the one at birth | **Done** 2026-12-25 with 5 and 9: Keep compares with the genes of now, and `genes_changed_since_birth` stands in its answer and in the specimen. |
| 2 | 2026-12-25 | S (S3, S4) | B | `engine_commit` of `/api/about` and of a specimen should be able to be null. A program built outside git and without `GENESIS_COMMIT` does not know it, and a made-up value would be wrong. | The server sends null; the reader of the client refuses the answer then. Every build with git or `GENESIS_COMMIT` is right. | yes: null is right where the commit is not known. **Done** 2026-12-25: server, types, page. |
| 3 | 2026-12-25 | S (S3, S4) | B | `next_test_tick` and `every_ticks` of `/api/question` should be able to be null while the server does not test its own world (S5). | The server sends null. | yes, until the server tests its own world. **Done** 2026-12-25: server, types, page. |
| 4 | 2026-12-25 | S (S3, S4) | B | A watch is followed from the picture it was opened on, and that picture is up to one frame older than the simulation. The ticks between the two were not measured. The page should begin the watch (`from_tick`) not at the next frame, which can still lie in the gap, but as request 8 says. | `measured` is null when `from_tick` lies in that gap, and the answer is stored all the same. | yes, with 8. **Done** 2026-12-25 with 8. |
| 5 | 2026-12-25 | S (S3, S4) | B | Added keys: `candidates` and `drawn_in_cell` in the log entry of an opened watch, `track` (hash of the stored way) in that of an answered one, `genes_changed_since_birth` at a specimen (answers request 1), `source` at each stored score. Types and examples do not name them yet. | The server sends them; a reader that ignores unknown keys is not disturbed. | yes: the types and examples name them. **Done** 2026-12-25: types and examples have all of them. |
| 6 | 2026-12-25 | S (S3, S4) | B | `/api/question` lists all 342 stored scores of the archive and the long runs, about 200 kB. The example has a handful. One new `way` is `variant_touched_copy`: a copy of a world in which people set off an eruption. | The page asks for it only when the sheet is opened. | yes: asked for only when the sheet opens. **Done** 2026-12-25: `variant_touched_copy` is in the document. The page decides by `not_counted`, not by `way`. |
| 7 | 2026-12-25 | S (S3, S4) | lead | For the container: `GENESIS_COMMIT` at build time, `GENESIS_OWNER_KEY` at run time; `verification/gates.toml`, `verification/report/subsystems.json` and `artifacts/swim_scores.jsonl` in the build context; `people.sqlite` and `*.record.sqlite` on the volume, next to the database. In `.gitignore`: `*.record.sqlite`, `*.server.lock`, `people.sqlite`. | The server starts without any of these variables: it says that it has no commit, and only its own computer may act as the owner. | Done 2026-12-25: Dockerfile, compose file, .dockerignore, .gitignore, README. The container was not built again yet. |
| 8 | 2026-12-25 | S (fixes after review) | B | The answer to `POST /api/watches` has the added key `begin_from_tick`: the first tick whose way is measured. The server answers only when its picture has reached it, at most 4 s later. A watch must begin at this tick or later; it is null when the body was not awake any more. The types should name it, and the page should use it as the least `from_tick`. | An answer with an earlier `from_tick` is stored with `measured: null` and not refused: the client treats a refusal as final, and the observation would be lost. A page that waits for the next picture after the answer is safe already. | yes: `begin_from_tick` is the least `from_tick`. **Done** 2026-12-25: server, types, examples. Page **done**: a watch begins at this tick, or at the later one that is on screen. With null the page says that the body is no longer awake, and the watch is stored as not finished, without ticks. |
| 9 | 2026-12-25 | S (fixes after review) | B | `genome_hash` and `genes_match` cannot say "not known". For a body from before the record the server knows only the genes of the first copy. Added key `birth_genes` in a step of `/api/line`, in `/api/fate`, `/api/portrait` and the answer of Keep: `recorded` (`genome_hash` is that of birth), `first_copy` (it is that of the first copy, and no virus had changed this body by then) or `unknown` (a virus had, so the genes at birth are not known). Allow null for both keys, or show the words for `birth_genes`. | `genome_hash` is the hash of the first copy for the last two. Keep says `genes_match: false` and `genes_changed_since_birth: true` for `unknown`. `/api/portrait` gives the genes of the body in that copy. | yes: null for both, and the words for `birth_genes`. **Done** 2026-12-25: server, types, examples. Page **done**: `GENES_UNKNOWN` in the line, its table ("not known") and Keep. |
| 10 | 2026-12-25 | S (fixes after review) | B | `disagree` should be able to be null when nothing was measured. | The server sends false. `measured: null` next to it says that nothing was compared. | yes: null. **Done** 2026-12-25: server, types, page. |
| 11 | 2026-12-25 | S (fixes after review) | B | `watchLimit` holds only for bodies drawn from all that are awake, each counted once. Watches have the added key `counts_by_lot` with just those, next to `counts` with all: in `/api/watches` (also by day) and in the answer to a watch. The page should compute the limit from `counts_by_lot`. | `counts` counts all answers, as the contract says. The method sheet says which ones the limit needs. | yes, with B9: the limit comes only from `counts_by_lot`. **Done** 2026-12-25: server, types, examples. Page **done**: the limit comes from `counts_by_lot` and from nothing else, and a line below says how many of the watches those are. A server without this key gives no limit. |
| 12 | 2026-12-25 | S (fixes after review) | B | An answer that comes later than 30 minutes is kept with the added key `late: true`, but its watch stays counted as `not_finished`: a number that was given out does not change later. | The same. A page that shows the answer should say that it came too late to count. | yes: the page says that it came too late to count. **Done** 2026-12-25: server, types, examples. Page **done**: "Your answer came more than 30 minutes after the watch was opened. It is in the log, but it came too late to count.", and a shorter one in the log. |
| 13 | 2026-12-25 | S (fixes after review) | B | `/api/status` has the added key `record` (`open` or `offline`) for the family record, as `log` is for the people log. Both come back without a visitor. | The addresses of the record answer `record_offline` meanwhile. | yes. **Done** 2026-12-25: server, types, examples. Page **done**: the card, the line and "Since you were last here" say that the family record does not answer. |
| 14 | 2026-12-25 | S (fixes after review) | A | `/api/since`: who is awake is looked at every 64 ticks. `changed` compares with the last look at or before the visit, so it is also true for a body that woke up to 63 ticks before it. Added key `woke_between` in `followed`: the ticks of the two looks between which it last woke, or null. The page should write "woke between tick x and y". | `changed` is never false for a body that did wake after the visit. | yes: "woke between tick x and y". **Done** 2026-12-25: server, types, examples. Page **done**: "Organism X woke between tick a and tick b." |
| 15 | 2026-12-25 | S (fixes after review) | B | Looks have no author: the method sheet says that nobody is recognised, and with the hash of the browser key next to place and time that was not true. So `GET /api/mine` has no looks. The list of what a browser wrote should not promise them. | The server leaves them out. | yes: the list does not promise looks. **Done** 2026-12-25: server, document. Page **done**: the words at the key say that looks are counted without it and are not in the file. |
| 16 | 2026-12-25 | S (fixes after review) | A, B | Limits for one browser, so that one cannot fill the log for all: 30 entries a minute, of them 12 looks; all browsers together 60, of them 40 looks; 600 looks a day, after which a look answers 200 with `stored: false`; 4 watches open at the same time, then `try_again` with the real number of seconds. An answer to an open watch is never refused by a limit, and it frees its place at once. | The refusals are those of the contract (`log_busy`, `try_again`). | yes: these limits belong into the contract. **Done** 2026-12-25: section 6, Limits. |
| 17 | 2026-12-25 | S (fixes after review) | B | Two copies of a world made at the same tick have the same `world_key`, since it is made of seed, first state and program. Their entries cannot be told apart. The hash should also hold the number of the world or the time it began. | The server measures a watch in the world it was opened in. Everything else is counted for both. | yes: the key also holds which copy it is, and stays the same over restarts. **Done** 2026-12-25: section 1, World. Every world but the main one adds its number. The main world keeps the key it had. |
| 18 | 2026-12-25 | S (fixes after review) | B, lead | The draw of a watch is computed from the number of the entry and the tick, which are public. Everybody can check it, but a program can also wait for a tick at which it gets the body it wants. A secret of the day whose hash is in the log at its beginning, and which is published at its end, would close that. | The method sheet of `watch_counts` says so. | yes: a secret of the day, its hash in the log at the beginning, published at its end; `scripts/check_log.py` checks the draws of finished days. **Done** 2026-12-25: section 6, The secret of the day. `scripts/check_log.py` and `/api/log/check` check the draws, and the method sheet of `watch_counts` says what holds before the day is over. |
| 19 | 2026-12-25 | S (fixes after review) | B | No glaciation is recorded: the engine has no such event, and nothing derives one. Take `glaciation` out of the list of events and out of the sentence "No impact, great eruption or glaciation is recorded in this world.", or fix a threshold from which on the ice counts as one. | `events` has impacts and great eruptions only. The sentence claims a search that nobody makes. | yes: `glaciation` goes out of the list and the sentence, because nothing looks for one. **Done** 2026-12-25: list, sentence, types, examples. |
| 20 | 2026-12-25 | S (fixes after review) | B | `POST /api/mine/delete_words` and `POST /api/owner/words` with `delete` have the added key `cleared`. False: somebody read the log at that moment, so the words are gone from every answer but still in its journal on the disk. The server removes them there as soon as the reader ends. | The same. | yes. **Done** 2026-12-25: server, types, examples. Page **done**: it says so when `cleared` is false. |
| 21 | 2026-12-25 | S (fixes after review) | B | Keep refuses with `deaths_not_recorded` (it has `from_tick`) when a body is gone and its death lies in a time without deaths on record. The page puts "This body is gone, so it cannot be kept." before it. `not_on_record` was not true for it. Signs that nobody can see in a name, text or signature are stored as spaces; those that join letters or emoji stay. | The same. | yes. **Done** 2026-12-25: section 6. |
| 22 | 2026-12-25 | S (fixes after review) | lead | The browser side asks for a figure `watch_rise` (its request B6). `FIGURE_KEYS` in this branch does not have it, and the client refuses the whole of `/api/about` when it finds a key it does not know. So the entry has to come into `world-server/src/figures.json` together with the key, when the branches are joined: `{"key": "watch_rise", "label": "Rise and fall", "unit": "mm", "counted": "Height at the end of the watch less the height at its beginning. Above zero it rose.", "not": "Not its own doing: a body also sinks because it is heavier than the water, and it is carried up and down. The way up and down between is not in it.", "computed": {"file": "world-server/src/watch.rs", "function": "Way::rose_mm"}, "check": null, "source": "/api/log?kind=watch", "limits": [], "scales": ["ocean_depth_m"]}` | The test `every_figure_of_the_contract_says_where_it_comes_from` fails until the entry is there. | yes: at the join, with the line that stands here. **Done** 2026-12-25. |
| A1 | 2026-12-25 | A | render owner | `Renderer.cut()` also takes the fields of the planet anew: today a planet with another tick is drawn with the old fields for up to 1.5 s, which is wrong for a cut to a stored planet and for the wipe | `Observatory` hands over another `counted` object for each stage, which makes the renderer take the fields at once | yes: a cut between stages must not show one tick with the fields of another. `Renderer.cut()` does it now |
| A2 | 2026-12-25 | A | B | one frame of a sheet after the join: the page uses `src/hud/sheet.ts` (this section gives the frame to A), so `src/sheets/frame.ts` stays with the test page, and `sheets.css` leaves out its rules for `.sheet`, `.sheet-head`, `.sheet-body` and `.sheet-close`. This is also the answer to B2 | both frames use the same class names and the same behaviour, so the join works with either | yes: `src/hud/sheet.ts` is the only frame. `src/sheets/frame.ts` is gone, and the test page shows the product's frame with the product's `style.css` |
| A3 | 2026-12-25 | A | B | `--panel` is the opaque colour, for headings of tables that stay in place; the 94 % are in `--sheet`. All other names of section 11 are as in the plan. This is also the answer to B3 | done in `src/style.css` | yes: a heading that stays in place must hide what scrolls under it. The tokens are only in `src/style.css` |
| A4 | 2026-12-25 | A | lead | B1 (`id` and `cell` in the argument of the `method` sheet) changes `host.ts`, which A does not own alone; A agrees to it | the click on a number passes on what `figureOf` gives | yes: with B1 |
| A5 | 2026-12-25 | A | lead | `actsOffBecause` also turns Look, Keep and Ask off while the picture is only late ("Picture is 14 ticks old"); the plan does so only without a connection. A `late` key in `Link`, or `live` staying true while connected | the page does not ask `actsOffBecause` while it is connected and late | yes: `Link` has `late`. Late is not lost, so `actsOffBecause` turns the acts off only while `live`, `late` and `paused` are all false |
| B1 | 2026-12-25 | B | A | `id` and `cell` (both optional) in the argument of the `method` sheet and in `figureAttributes`/`figureOf`, because the raw answer of a number about one body needs its address | `src/sheets/figure.ts` remembers what each number is about by its other four attributes; a number made without `figure()` gets its address from the selected body | yes: a number about one body must not open the raw answer of another. `figureAttributes(…, {id, cell})` writes `data-about-id` and `data-about-cell`, `figureOf` reads them |
| B2 | 2026-12-25 | B | A | `Host.open` and `Host.close` go through `SheetFrame` in `src/sheets/frame.ts`, which has the heading, the close button, the widths, the focus that returns, Escape, and the method sheet on top of another | only the test page uses it | yes: with A2 |
| B3 | 2026-12-25 | B | A | the tokens of section 11 as CSS variables with these names: `--ink --panel --text --quiet --person --fault --live --rule`, with `--panel` at 94 % | `test/sheets/page/page.css` defines them for the test page; `sheets.css` uses them and defines none of them | yes, except that the 94 % are in `--sheet`: see A3 |
| B4 | 2026-12-25 | B | A | the card of a body that is not awake calls `showFate(root, host, id)` from `src/sheets/fate.ts`: the sentences of `fateWords` with their numbers as buttons, nothing at all while the server does not answer | shown on the test page only | yes: the card writes `fateLines(fate)`. It has asked for the fate itself already, so `showFate` would ask twice |
| B5 | 2026-12-25 | B | A | a sheet may change its own title: "Keep organism 88,871", "Something here swims." (the question after a test that passed) follow from its argument and its answer, and `Sheet.title` is one fixed text | `src/sheets/heading.ts` finds the `h2` of the frame from inside and writes there | yes: `Sheet.mount` gets a fourth argument, the frame, with `retitle(title)` and `covered`. `src/sheets/heading.ts` is gone |
| B6 | 2026-12-25 | B | lead | a figure key `watch_rise` with a method, for `rose_mm` of a watch ("It sank 972 mm."): the vertical way is mostly sinking and is said apart from its own way | that one number is plain text, all others of a watch open their method | yes: it is a measured number like the others. `watch_rise` is in `FIGURE_KEYS`; `figures.json` of the server needs its entry |
| B7 | 2026-12-25 | B | A | to know after the join, as answer to A2: `sheets.css` has no rules for the frame any more but three it needs (`.sheet` is a column, `.sheet-head` keeps its height, `.sheet-body` scrolls and may fill its height); `frame.ts` is for the test page. During a watch the sheet is a small card at the top, also on a phone, by a rule with `#sheets` in front so that it wins over the frame | checked with both branches together | yes: kept as described |
| B8 | 2026-12-25 | B | A | `[data-figure] { min-width: 24px }` leaves a gap after a short number in a sentence ("moved 0    mm"); better only where numbers stand in a column | `sheets.css` takes it back inside `.sheet` and makes the place for the click 24 px without moving the text | yes: a gap in a sentence reads like a missing word. The width is only for numbers in a column (`.readings`) |
| A6 | 2026-12-25 | A, B | S | every POST that stores something (`/api/watches`, `/api/watch/{seq}/answer`, `/api/specimens`, `/api/notes`, later `/api/predictions` and `/api/plans`) takes an id that the browser chose, and the same id again gives the first answer: an answer that was lost on the way must neither be called "not stored" nor be stored twice | the page says "No answer came. It may or may not be stored.", and before it sends again it looks for the entry in `/api/mine`. A watch that was opened while its answer was lost stays open | yes: `request_id`, 32 hex digits, kept with the entry; the same key and id give the first answer again. **Done** 2026-12-25: section 1, Sending again; server, types, examples. `People.send` makes an id by itself. Page **done**: `Once` keeps the id of a request without an answer and sends the same again. The page does not search `/api/mine` any more, and a watch whose opening answer was lost is asked for again, not left open. The server has no `/api/predictions` and `/api/plans` yet; both will take it. |
| A7 | 2026-12-25 | A | S, B | figure keys with a method for the numbers of the card that have none: gut fill, lowest point, parents, mirror symmetry, rotational symmetry, side branches | these are plain text in the card, all others open their method | yes: six keys with a method each. **Done** 2026-12-25: `figures.json`, `FIGURE_KEYS`, and `gut_fill` in `/api/organism`. The lowest point is computed by the page (`lowestPoint` in `census.ts`). Page **done**: all six open their method in the card. |
| A8 | 2026-12-25 | A | B | the comment of `Nearby.by_person` in `host.ts` should say what the page does: true while a person steers, and after a move that began once somebody had used a pointer or a key on this page; false where the page went before anybody touched it, however long the picture stays there | the page does so, the comment says less | yes. **Done** 2026-12-25. |
| A9 | 2026-12-25 | A, B | lead | a label for a stored body in the living place: "Stored picture, not live." of `storedLabel` is not true there, since the place, the water and the light are those of now | "Tick 40,960. A stored body, not live. The place and the light are of now." from `src/sheets/line_model.ts`; `storedLabel` stays for whole stored planets and for the picture inside the sheet | yes: "Tick 40,960. A stored body, not live. The place and the light are of now." **Done** 2026-12-25. |
| B9 | 2026-12-25 | B | S, lead | the limit "fewer than {limit} in 100" holds only for bodies that were drawn from all that are awake. The answers of a watch, of `/api/watches` and of its days need the counts of just those (`counts_by_lot`), and the page computes the limit from them | under the limit stands: "Bodies that were drawn in one chosen place are counted too. The limit holds as far as the place makes no difference." | yes, with 11. **Done** 2026-12-25 with 11. The sentence about chosen places is gone: it is not needed any more. |
