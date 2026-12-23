# Decisions log

Owner-approved choices that differ from `docs/MASTER_SPEC.md` or from rules the project set for itself.
`verification/gates.toml` and `sim-world/src/flux.rs` stay frozen; nothing here changes a gate threshold.

## 2026-12-23, week 1 plan (approved by the owner)

| # | Decision | Differs from | Why |
|---|---|---|---|
| 1 | Browser work starts now, on development worlds. Final gate captures are retaken on certified worlds. | `MASTER_SPEC.md` 0.2 item 2 (Phase A before shaders), `PHASE_B_ARCHITECTURE.md` section 4 (`naga` after Phase A) | Runs alongside the biology work instead of after it. |
| 2 | The viral strain limit rises from 4,096 to 16,384 in the physics profile that is finally chosen. | `MASTER_SPEC.md` 1.3 (`viral strains 4,096`) | At 4,096 the arena filled at tick 33,632 of a 40k pilot and refused 13,408 strains. At 16,384 there were no refusals (`scratch/wave2b2_viral/`). |
| 3 | One physics profile applies everywhere: worlds, calibration, evolution, eruption pairs, pilots, the speed benchmark and the Gate 2A swim test. A new-physics switch stays only if it helps evolution. | Earlier practice: pilots, benchmark and gate each used different switches | A pilot result has to carry over to the gate. |
| 4 | The 400 ticks/s rule applies to that chosen profile, still measured on 8 threads. The separate R2B benchmark and its own 10.12 ms solver limit are retired. The frozen 12.0 ms (8 ms x 1.5) and 20 core-ms limits stay. | Self-imposed R2B target (`verification/src/bench_r2b.rs`) | 10.12 ms has no source in the frozen gates. Relaxing the 400 rule itself would need a new owner decision. |
| 5 | Evolution work stops after 4 rounds or 12 days. If swimming still fails, Gate 2A is reported as not passed. | - | Avoids an open-ended search. |

## Open, not decided

- Mesh method: the spec says Surface Nets, the Phase B document says marching tetrahedra (as in `sim-life/src/hull.rs`). Work starts with marching tetrahedra because a reference exists.
- View 2 of Gate 4 needs visible plant sway. The largest movement in the newest pilot is 0.038 mm.
- How the energy level (`photon_ratio`) is chosen for the certified run.
