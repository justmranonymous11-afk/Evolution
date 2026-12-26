# Why swimming does not evolve, and what to try next

Written 2026-12-25 for commit 89dd041, line numbers included (`lib.rs` = `sim-life/src/lib.rs`). Gate 2A asks two numbers at 200,000 ticks: `v_ratio >
3` and `taxis_gain > 0`. This brief changes neither. Two independent studies came first; their main claims were re-run or recomputed, and this text
gives the corrected version. Each statement is marked **[M]** measured, **[C]** read in the code or derived from it, or **[G]** a guess. "se" is the
standard error; ranges are 95 %.

Units: 32 ticks = 1 second. The gate's v_ratio is the length of the path swum per second divided by 5 mm/s, so the bar is 1.5 cm/s. One generation is
about 2,200 ticks at the population limit and 2,600 below it: 40,000 ticks are about 18 generations and 200,000 ticks about 90 of them. Income is
counted in micromoles of carbon.

**First result after writing (2026-12-25):** experiment 5.1 was run. Swimmers that already exist do not hold themselves under `v21-r2`: their share fell from
2.5 % to 0.8 % in 8,192 ticks. New physics (5.3) therefore comes first.

## 1. The answer in short
1. **Under today's physics strokes pay only for bodies that also bite [M].** In world 20261128 under `v21-r2` the same bodies were run with and
   without their strokes. Biters had 3.58 young against 1.58, and 1.88 against 0.96 of these were alive at the end. About equally fast swimmers that
   do not bite: 0.34 against 0.28 young and no more food.
2. **For everyone else moving sideways earns almost nothing at the speeds bodies reach.** So muscle, nerve and a steady swim command are not pulled
   together by anything on the way to a hunter.
3. **A hunter needs five parts at once**: gut, muscle, nerve, a drive weight and a bite weight. In the three `v21-r2` worlds checked (from one cell),
   0 or 1 of up to 8,000 bodies gives a bite command and could bite. The origin is the bottleneck, not the upkeep.
4. **The old worlds that swam were paid for it.** Until commit c000a4d (2026-12-08) uptake from the water contained `+32 x own swimming speed`, while
   water streaming past a still body counted `3 x`. Worse, on the bed the "own speed" was mostly the current: any tiny stroke switched the bonus on.
   Every saved world with v_ratio above 1 grew up with this hidden reward **[C]**. The engine now has 3 x for both (`v21-base`) or no effect of flow
   (`v21-r2`).
5. **No effect of flow is not real physics either.** Around a body 1.5 cm wide the still water layer limits uptake, and any relative motion thins it.
   An honest version treats current, sinking and strokes alike (5.3).

## 2. What is measured
**The chain of parts [M].** Bodies that are grown and not anchored, then those that also have muscle, then nerve, then a drive weight, then real
strokes, at `v21-r2` (first row: seed 20261224 at 40k):

| world | grown, free | + muscle | + nerve | + drive | strokes |
|---|---|---|---|---|---|
| 20261224, 40k | 6,830 | 712 | 20 | 17 | 17 |
| 20261224, 80k | 4,557 | 2,318 | 17 | 3 | 0 |
| 20261221, 40k | 5,370 | 2,603 | 32 | 1 | 0 |
| 20261221, 80k | 7,179 | 2,882 | 115 | 4 | 3 |
| 20261221, 102k | 7,617 | 3,784 | 32 | 4 | 2 |
| 20261150, 40k | 7,808 | 4,566 | 72 | 59 | 48 |

Muscle spreads by itself (it helps bodies in other ways); nerve stays at 1-4 %. Swimming fades in every long run: seed 20261224 scores 0.07 at 40k and
0.000 at 60k and 80k; seed 20261221 scores 0.013 at 80k and 0.016 at 120k.

**Muscle is too thin as well [M].** An earlier statement said 680 to 4,400 bodies per world "could pass 3 if driven". That probe set the stroke to
full size and skipped the muscle and nerve factors (`tanh(10 x muscle)`, `tanh(16 x nerve)`). With their real muscle and a good nerve (0.12), the
share above 3 is 0.8 % (20261221, 80k), 10 % (20261224, 40k) and 42 % (20261224, 80k). Bodies of 20261221 need muscle above about 0.12, those of
20261224 above 0.06; today's median is 0.05.

**Many driven bodies wriggle on the spot [M].** Driven at full strength for 8 seconds, bed bodies of 20261221 swam a path of 6.2 cm but ended 0.6 cm
from the start; bed bodies of 20261224 (80k) 12.7 cm and 5.1 cm. Floating bodies are carried 13 to 16 cm by the water in that time, and their own
strokes add about 1 cm. The gate counts the path (`lib.rs` 23096). Do not read a rising v_ratio as "it goes somewhere"; look at `net_disp_v_ratio` in
the swim probe too.

**What moving earns without biting [M].** Half of the bodies were moved for free, or given honest paid strokes; the same bodies in the untouched world
are the comparison.

| test (world) | income | births |
|---|---|---|
| carried sideways 1.6 cm / 16 cm in 16 s (20261224, 40k) | 0 / +0.6 % | 0 / 0 |
| carried 80 cm | +6 % (bed eaters +19 %) | +0.02 (se .01) |
| put 1.9 m away / into a neighbour cell | +11 % / +13 % (se 2) | .245 to .357 / to .460 |
| carried at 1.5 cm/s for 32 s (20261221, 80k), bed / floating | +5 % (se 0.8) / -8 % (se 4) | +.02 (se .03) / 0 |
| honest full strokes for 32 s (20261221), bed / floating | +1 % / -17 % (se 4) | 0 / -.08 (se .07) |
| honest full strokes (20261224, 80k), floating | -21 % (se 2) | .588 to .431 |
| put 0.42 m **higher** | +21 % | .245 to .400 |

So food and light change over 0.8 m and more, a present swimmer covers 2 to 14 cm in its life, and a gate-speed swimmer about 1.2 m. The first steps
are worth nothing. Height is worth a lot, but see the next point.

**What strokes earn a biter [M].** World 20261128 under `v21-r2`, every swimmer once free and once without strokes (it can still bite), 1,024 ticks
after 1,024 ticks of settling: all 196 strokers 1.11 against 0.62 young (difference 0.21 to 0.83), income 170 against 132. A first run without
settling: 1.41 against 0.95 for 115 bodies. All of the gain sits in the biters (24 bodies: +2.0 young, se 0.5, food 138 to 242); 61 swimmers without
any bite weight gained +0.07 (se 0.05). One world, one family, 11 cells with biters: strong, but narrow. **A caution [C]:** bite power contains `0.60
+ 0.80 x closing speed / 2.5 cm/s` (`lib.rs` 43688, 43936, 44727), which is 1.5 times at 0.9 cm/s. The kinetic energy of a 3 g body at that speed is
about 0.1 microjoule, against 8,000 for one bite, so this factor has no obvious physical basis. It counts any relative motion, not only strokes, but
part of the gain may come from it rather than from meeting more prey. The owner should decide on it before a world is certified.

**Height cannot be reached with muscle [M].** 99.9 % of grown free bodies rise or sink on their own at more than 1 cm/s; the median is 7 to 12 cm/s,
and 12 cm/s is the engine's ceiling (`mechanics.rs` 7550). A strong swimmer makes about 1 cm/s. Bodies lifted by 0.42 m lost half of it in 2 seconds
and all of it in 8. Up-and-down strokes would therefore change nothing now; height is a matter of body density (fat, minerals), which already evolves.

**The price [M].** Full strokes cost 2 to 5 % of what a body burns. But only the surplus can become young; against income minus burnt it is 3 to 6 %
(20261221), 19 % (20261224 floating) and 54 % (20261224 bed).

**The archive [M].** "Best ever 1.99" is wrong for what is saved. Recomputed from the pilot reports (top 32 bodies, 200,000 ticks): 3.36 and 3.44
(`scratch/ckpts_step1m`, seeds 20261126, 20261128), 11.86 (`step1n`, 20261127), 3.76 (`step1o`, 20261126), 2.46 (`step1p`, 20261126), 1.85
(`verification/report/pilot_200k_step0b`, 20261128). The other 15 of 21 are below 1.3. **None of them passed the gate:** in that same standard test
the taxis gain was below zero in the four fastest worlds (-0.37, -7.0, -9.6 and -1.07 mm). It was above zero only in side tests (brains set back to
what they inherited, single signals, opposed signals, another group of bodies), and its sign flips between those, so treat it as a coin toss. These
were floating plants without a gut. By the commit history all of them ran with the 32 x term **[C]**; an audit of that time
(`scratch/*step1l_diag.md`) already says "swimming already pays phototrophs". The term was not enough on its own: `step1q` had it too and reached
0.05. They are no evidence for a pass, and the `step1` checkpoints no longer load.

**What the old term did [M].** The engine of commit 5019664 was built again and run on two worlds of its time. In 20261127 (90 % "swimmers", nerve
only 0.014) bodies on the bed have a recorded own speed of 2.6 cm/s; the same bodies make 0.22 cm/s in the present engine, and the cell they lie in,
not their stroke, explains 71 % of the old number. It was the current. With the term, the 7,729 carriers of muscle and nerve took up 58 units of
carbon from light in 512 ticks, without it 30 (same start, same bodies); 75 % against 63 % of them lived to the end; and their share of the population
went from 94.4 % to 93.9 % against 90.2 %. So that world selected twitching, not swimming, and the bonus held it. In 20261128 the speed is real (0.9
cm/s in both engines). With the term the 115 swimmers left 110 descendants after 2,048 ticks (share 2.27 to 2.19 %), without it 63 (1.26 %).

## 3. Refuted or corrected
| claim | verdict |
|---|---|
| "Best ever 1.99" | Wrong for the archive (3.4 to 11.9), but every high score comes from worlds that paid for strokes. |
| "Hundreds to thousands of bodies pass 3 if only driven" | Only if muscle and nerve limits are skipped. Really 1 to 42 %, on path speed. |
| "Real full swimming was tested and does not pay" | Half true: on the bed most driven bodies did not get anywhere. Carried bodies do gain, from 0.8 m on. |
| "The 1.99 family was a passing state that died out under its own physics" | Wrong: that test ran it without the reward it grew up with. With it, it holds steady (115 to 110 against 115 to 63). |
| "Moving pays nothing, also for evolved swimmers" | Wrong for biters at 0.9 cm/s. It was tested in 20261127, whose bodies make 0.2 cm/s today. |
| "Hunting fixed muscle and nerve in 20261127" | Not shown: twitching was paid there at the same time, and nerve is only 0.014. |
| "Up-and-down strokes are the best new physics" | Refuted by the sinking speeds (section 2). |
| "Mutation wears swimming down" | No: 0.3 to 0.7 % loss per birth. Without a payoff it is drift and a weak cost that remove it. |

## 4. Where the two studies disagreed
- *No payoff* against *too rare an origin*: each is right about a different body. A swimmer that does not bite gains nothing, so it is lost whatever
  the supply. A swimmer that bites gains a great deal, and there supply is the limit.
- *Extra income does not become young at the population limit* against *a 25 % income gain still wins there*: in 512 to 1,024 ticks refused births
  hide the gain (20261221: +35 % income, +0.02 young). Below the limit it shows at once (20261224, 80k: +5.5 % income, +0.145 young, se .046). Over
  many generations only the model speaks for it **[G]**.
- *Continue 20261127?* No. That world selected twitching, and carriers of a nerve have half as many young there now (0.49 against 1.15 per body in
  1,024 ticks).

**Still open.** Whether hunting can start from one cell within 200,000 ticks. Whether anything pays for direction, which `taxis_gain` needs. What
biters eat apart from their own young (partial bites and bed food were not separated), and how much of their gain is the closing-speed factor. Why
bodies at the surface show slip. Of the experiments below only the plain arm of 5.1
has been run beyond the windows quoted. All windows are 512 to 2,048 ticks in one
world each.

## 5. Experiments, in order
Order = expected gain per hour of computing, existing switches first. The order is a judgement **[G]**; the numbers it rests on are given.

### 5.0 The filter: does a stroke pay? (minutes, exists as a tool)
`limits mask2` runs one world twice, strokes stopped once in the odd and once in the even bodies, so every swimmer is its own control. `payoff ride
... drive` gives half of all muscular bodies honest, fully paid strokes. Rule: new physics goes into a 40,000-tick run only if driven bodies gain at
least 10 % income **and** do not have fewer young. Today: +1 % on the bed, -17 to -21 % floating.

### 5.1 Let the biting swimmers continue (exists)
*Change.* None. Continue `verification/report/pilot_200k_step0b/pilot_20261128_200000.gnsz` under `v21-r2` for 40,000 ticks; second arm with
`--mutation-rate 0.2`. The stop rule can be read from `swim_parts.muscle_and_nerve` divided by `population` in `series.jsonl`.
*Why.* It skips the rare origin and asks the decisive question: does honest physics hold, spread and speed up swimmers?
*Evidence.* 115 swimmers left 177 descendants in 2,048 ticks (share 2.27 to 2.49 %, one window). One mutation in 42 from this family already gives a
body above 3, mostly through a smaller adult plan.
*Predicts.* Share of bodies with muscle and nerve from 2.7 % to above 5 % after 8,192 ticks and above 10 % after 40,000; v_ratio from 1.6-2.0 to above
2.5. *Stop if* the share is below 2 % after 8,192 ticks. Then even the best case fades and only new physics can help. *Cost.* 15 CPU minutes to the
stop point, 1.2 CPU hours to 40,000. **It never counts for the gate**: this world grew up with the old reward.
*Result of the plain arm, 2026-12-25 [M]: the stop rule fired.* After 8,192 ticks the share of bodies with muscle and nerve was 0.8 % (45 of 5,683), from
2.5 % (129 of 5,062); real strokers fell from 115 to 44. v_ratio of the 32 best fitting bodies stayed between 1.3 and 1.5. The early gain (115 to 177
descendants in 2,048 ticks) did not last. So `v21-r2` does not even hold swimmers that already exist: **5.3 moves to the front.** Details in
`docs/EVOLUTION_ROUNDS.md`.

### 5.2 Four times the mutation rate, from one cell (exists)
*Change.* `run-world --profile v21-r2 --mutation-rate 0.2` (default 0.05; the light term raises it to at most 0.25, `lib.rs` 50476).
*Physical reason.* The rate is a free number in the model and favours no trait.
*Evidence.* At 0.05 about 2.4 new weak swimmers appear in 40,000 ticks and an existing one is lost in 0.3 to 0.7 % of births. If one in six of them
can also bite (the share of the needed gut and bite weight at 20261221, 80k), that is 0.4 biting swimmers per 40,000 ticks, 2 per 200,000; at 0.2 it
is 1.5 and 8. **[C]** rough arithmetic, most of these lines die by chance.
*Predicts.* About 10 new weak swimmers per 40,000 ticks; in one of two seeds at least 20 bodies that meet the bite conditions and 50 bodies eaten by
80,000 ticks. v_ratio may still be below 0.3 at 40,000. *Stop if* neither seed shows this by 80,000, or body size or the number of families falls by a
quarter at 40,000. *Cost.* 0.5 to 0.8 CPU hours per seed to 40,000, about 2 to 80,000.

### 5.3 Honest water renewal at the body surface (small new physics, one function)
*Built 2026-12-25 with corrections, see entry 8 of `docs/EVOLUTION_ROUNDS.md`: it can pay at the surface, not on the bed, and it averages the speed over 4 s.
Selection does not use it yet: confirmed in neither of two further starts (entry 8d).*
*Change.* In `aquatic_sh_transport` (`lib.rs` 3906) replace `3.0 * slip.min(0.04) * bl_escape` by `sqrt(1 + slip / slip0)` as a factor on the
still-water value, behind a new switch, and let the r2 branch (`aquatic_sh_transport_mode`, 3937) use it. Callers: 28622, 46982, 48386. `slip` is
`fluid_slip_ms`, the speed relative to the water settled every tick from the real displacement, whatever caused it (32395, 34583). For anchored bodies
take the current at canopy height from `local_water_current_3d` (3897). Keep the clamps (2.5; with nutrients 3.0). Never use `active_speed_ms` or any
stroke variable: that was the old mistake.
*Physical reason.* Transfer to a sphere in a flow grows as 2 + 0.6 Re^1/2 Sc^1/3 over a floor set by turbulence (Karp-Boss, Boss and Jumars 1996; for
colonies that swim to feed, Short and others 2006). For a radius of 7 mm and coastal mixing of 1e-6 W/kg this gives slip0 near 0.9 mm/s, in still deep
water nearer 0.3. **[C]** Arithmetic from textbook constants. Fix slip0 from the mixing level, write it down, and do not tune it to get swimmers.
Plant income is proportional to nutrient times this factor (46996).
*Why here.* It is the only candidate that pays the first weak stroke of a body that does not bite: +25 % uptake at 0.5 mm/s, x3 at 0.8 cm/s, on the
bed. In the archive about +35 % per cm/s gave a v_ratio above 3 in 4 of 21 worlds; that is an upper bound for the odds, because there only own strokes
were paid.
*What may go wrong.* It helps swimmers **only on the sea bed**. Measured passive slip: bed bodies 0 to 0.1 mm/s (37 to 68 % of all living time),
falling and rising bodies 40 to 110 mm/s, so those sit at the clamp without a stroke. Bodies may answer by floating or anchoring; that is an honest
outcome. It pays for motion, not for direction.
*Before the run.* (a) Bodies hanging at the surface have a recorded slip of 13 to 42 mm/s though they should nearly rest in the water; find out why
and correct it first. (b) Reset `photon_ratio` so that total plant income of a 40k world stays the same.
*Predicts.* Filter on 20261221 (80k), driven bed bodies: +40 % income or more. From one cell at 40,000 ticks: at least 100 bodies faster than 2 mm/s
and a top-32 v_ratio of 0.7. In the archive the two 40k runs above both marks (838 bodies and 0.75; 117 and 1.36) ended at 3.4; the seven that missed
a mark ended at 0.0 to 1.9. *Stop if* the filter gives less than +10 %, or both 40k seeds miss both marks. *Cost.* A day of writing and tests; filter
10 CPU minutes; 0.5 to 0.8 CPU hours per seed to 40k.

### 5.4 Biters that spare their relatives (small new physics)
*Change.* When strikes are settled (`lib.rs` 43560 to 43720) only `b == a` is excluded. Let bite success fall with the similarity of inherited surface
tags (`surface_tags`, compared as in mating, 22014).
*Physical reason.* Recognition of own tissue at the surface is common in sponges, corals and hydroids.
*Evidence.* All 184 bodies eaten in 2,048 ticks (20261128, loaded physics) were of the biting type, 178 of them newborn; none was unrelated prey. Of
the 3.58 young of a stroking biter 1.38 were eaten within the window.
*Predicts.* Same world, `v21-r2`, 8,192 ticks: eaten share of biters' newborns below 10 % (now about 46 %), growth of their share doubled. *Stop if*
biters lose income and do not turn to unrelated prey (0 today). *Cost.* One day; 15 CPU minutes per arm. Useless without biters.

### 5.5 Finer food patches on the sea bed (small new physics)
**Not to be built as a way to steering (2026-12-26, entry 10 of the rounds) [M].** Carried at 60 mm/s, bed eaters gain 38 % by going anywhere and 35 % by going to the best patch: finer patches would pay for moving, not
for a direction. The prediction below is the old one.

*Change.* `PATCH_COUNT` 16 to 256: 0.75 m patches to 0.19 m (`lib.rs` 929; `bed_patch_mask` 13383 has 16 bits and must grow; samplers 7156, 7201;
checkpoint format). Same total stock.
*Physical reason.* A resting body 4 cm long now eats everything within 0.56 m2, about 400 times its own footprint.
*Why.* It should shorten the distance after which moving pays from 0.8 m to about 0.2 m **[G]**, and food that differs from place to place can pay for
**direction**: today a move into a much emptier cell doubles income, a move into a fuller one costs 18 %.
*Predicts.* Filter, bed bodies with a gut carried at 1.5 cm/s for 32 s: income from +5 % to at least +20 %. Alone, no swimmers at 40k. *Stop if* the
filter stays below +10 %. *Cost.* Two days with the format change; filter 10 CPU minutes.

### 5.6 New after entry 4 of the rounds: what floating costs, and the season
- **The price of fat: studied, no change.** At tick 250,000 of the normal world 5,608 of 7,948 bodies float (37 of 8,192 at tick 80,000). The line of
  500 uJ (`lib.rs` 22879) is only 0.1 % of a floater's upkeep and is not the price of fat. Fat also takes room from light tissue (about 17 umol C per
  1,000 ticks) and has its share in building and upkeep. Against real tissue two errors stand against each other: building fat takes 6 or more times too
  little carbon, keeping it costs 3 or more times too much. Over a life the sum lies between half and twice the real price, and the sources do not say on
  which side. So nothing is changed. Raising the building carbon alone would hold floaters back, but that would be choosing the half that suits us.
  Details: entry 5 of `docs/EVOLUTION_ROUNDS.md`.
- **The season.** A year is longer than two whole runs and no gene can move the best temperature (291 K, `lib.rs` 28643). Two honest ways out, each as a
  new profile: a heritable best temperature with a real cost, or the yearly mean sun for evolution runs. Both change the physics, so the owner decides.

### 5.7 Low priority
- **Fair order of births** (`lib.rs` 50262: births come from 5 to 33 neighbouring cells at a time). A small model says it changes little **[G]**.
- **Finite spore life** (now about 455,000 ticks, longer than the run): at 86k ticks 26 % of recruits are old spores.
- **photon_ratio 3.5** to stay below the population limit: 20261224 left the limit at 60k and swimming faded anyway.
- **Single r2 switches off** (`--disable-sh-linear-slip=false` ...): no change in speed or price in 256 ticks; the 3 x flow term only refunds the
  strokes.

**Not worth trying:** up-and-down strokes (section 2); any uptake or mating bonus tied to own strokes; more ticks with today's settings and one seed
(three long runs to 100k-168k show nothing); another choice of bodies for the gate (no saved world this engine can load passes even with its 32
fastest bodies: 2.5 at best).

## 6. How to run it
    cargo build --release -p verification
    # a new world from one cell; can be stopped at any time and continues when the same command is run again
    target/release/verification --out runs/b run-world --seed 20261221 --profile v21-r2 --mutation-rate 0.2 \
        --until-tick 40000 --threads 2 --save-every 4096 --sample-every 1024 --score-every 20000
    # experiment 5.1, plain arm; the second arm adds --mutation-rate 0.2 and another --out
    target/release/verification --out runs/c run-world \
        --from verification/report/pilot_200k_step0b/pilot_20261128_200000.gnsz --profile v21-r2 --until-tick 208192 \
        --threads 2 --save-every 2048 --sample-every 1024 --score-every 4096
Every line of `series.jsonl` counts the living bodies that have the parts of a swimmer (`swim_parts`): `grown_free`, `muscle`, `nerve`, `drive` and
`strokes` are a chain, each a subset of the one before; `muscle_and_nerve`, `could_bite` and `gives_bite_command` count all bodies.
`pilot-taxis` also grows worlds from one cell, but there `--start-seed` is an offset added to 20261126 (95 = 20261221, 98 = 20261224, 24 = 20261150).

**Seeds.** Use 20261221, 20261224 and 20261150: the 40k worlds of the last two are in the repository
(`scratch/step1_r2_A5_matched`, `scratch/r2b_seed24_40k`); the 80k worlds named above are not, make them with `run-world` first (1.2 h each). For old
history 20261126 to 20261128; note that 20261126 is also the seed in the gate file, so do not tune on it. **Never run 20261226 to 20261230**
(offsets 100 to 104 in `pilot-taxis`; `--seeds 5 --start-seed 98` would touch them).

**Time per world as measured** (`v21-r2`, 1 to 2 threads on a crowded 4-core machine): seed 20261221 took 0.30 h of wall time to 40k, 1.2 h to 80k,
1.8 h to 98k. CPU per tick is 70 to 130 ms at the population limit and 31 ms at 1,750 bodies. So 200,000 ticks cost about 4 to 7 CPU hours per world
and 40,000 about 0.5 to 0.8 (the first 15,000 are nearly free).

**Statistics.** One pair of worlds proves little: chance alone moves the share of a family of 115 by about 0.35 points in 2,048 ticks. For the filter
compare the same bodies with and without, and resample whole cells, not single bodies (`an_mask2.py` does). For 40k runs use at least two seeds per
arm. To rise from one body to 32 a mutant needs +19 % young per generation in 40,000 ticks, or +4 % in 200,000.

**Decision rule kept from `docs/DECISIONS.md`:** a new physics switch stays only if it helps evolution (3); stop after 4 rounds or 12 days (5).
Suggested rounds after the result of 5.1: (1) write 5.3, first explaining the slip of surface bodies, filter it, then run it from two seeds to 40k;
beside it 5.2 on two seeds and the second arm of 5.1, which need no code; (2) 5.3 at the better mutation rate, and again on the biting family of 5.1;
(3) add 5.4 if biters appear, otherwise 5.5; (4) the best combination on three seeds to 200k.

## 7. Tools (`scratch/evo_tools`)
They are in `scratch/evo_tools`; `cargo build --release` inside that folder builds them. `WORLD`
is a `.gnsz` file; profile `none` keeps the physics it was saved with. Set `RAYON_NUM_THREADS`.
- `payoff ride WORLD PROFILE KIND SPEED TICKS OUT.tsv`: carries half of all bodies; KIND `h` sideways, `up`, `down`, `food`, or `drive` (honest paid
  full strokes); `base 0` is the untouched twin. `TREAT=mus` limits it to muscular bodies. Read with `an_ride.py BASE ARM...`, `an_did.py BASE ARM`,
  `an_drive.py BASE ARM...`.
- `payoff shift WORLD PROFILE KIND SIZE TICKS OUT.tsv`: one single displacement (`h`, `up`, `cell`); `an_shift.py BASE ARM...`.
- `payoff track WORLD PROFILE MODS TICKS none|even|odd OUTPREFIX`: follows every body, strokes stopped in even or odd ids; `an_mask.py OUTPREFIX.tsv`.
  MODS flips single switches of the profile: `none`, `slip`, `relief`, `area`, `slew`, `photon=3.5`, `mut=0.2`, ...
- `limits mask2 WORLD PROFILE WARMUP TICKS OUT.tsv`: the crossover filter of 5.0; `an_mask2.py OUT.tsv`.
- `limits reach WORLD OUT.tsv [EVERY]`: speed with real muscle and nerve, sinking speed, who could bite; `an_reach.py OUT.tsv`.
- `limits net WORLD PROFILE base|drive|still TICKS OUT.tsv`: distance really covered, against the path swum.
- `census census WORLD OUT.tsv [PROFILE]`: the chain of parts and a solo swim score for each body; `an_cens.py OUT.tsv` (about 5 CPU minutes).
- `census mutants WORLD out/NAME.mut.tsv PARENTS CHILDREN [PROFILE]`: what single mutations do; `an_mut.py NAME`.
- `census ledger WORLD OUTPREFIX TICKS [PROFILE]`: births, refusals, deaths, ancestry; with OUTPREFIX `out/NAMEL`: `an_led.py NAME`, `an_anc.py NAME`,
  `an_fit.py NAME CENSUSNAME`, `an_kin.py NAME`.
- `old_engine/`: follows a world of 2026-12-08 with the engine of that time (`git archive 5019664`, set the two paths in its `Cargo.toml`): `old_tree
  WORLD TICKS OUTPREFIX`.

## 8. Round 1 on the owner's computer, step by step
The cloud machine has 4 shared processor cores and no graphics card; a desktop computer should run several worlds side by side. One world at 200,000 ticks
needs one or two threads and about 1 GB of memory.

1. `git clone -b claude/admiring-cannon-kfo6ki https://github.com/justmranonymous11-afk/Evolution.git`, then make a branch `evolution/round-1`. Work and
   push there, not on `main`.
2. `cargo build --release -p verification` and `cargo test --release -p sim-life` before any change. Write down the processor, the number of threads and
   the time per 1,000 ticks of one world at 40,000 ticks.
3. Check that the computer gives the same worlds: `run-world --seed 20261224 --profile v21-r2 --until-tick 10000`; the state hash must begin with
   `bda2d373ab4d`. If it does not, stop and report it: results from two computers could not be compared.
4. First read what is already running in `docs/EVOLUTION_ROUNDS.md`. State on 2026-12-26: 5.1, 5.2 (seeds 20261221 and 20261224) and 5.3 are done and closed, 5.5 is not to be built. Free: 5.2 with seed 20261222, both
   rates, to tick 80,000. The repairs that follow from entry 10 are being built on the cloud machine; the many runs that test them need a computer with more cores.
5. After every experiment add one entry to `docs/EVOLUTION_ROUNDS.md`: what was predicted here, what was measured, seeds, ticks, commit, command, and
   whether the stop rule fired. A failed prediction is entered in the same size as a success.
6. New physics always sits behind a switch that is off by default; with the switch off the hashes in step 3 must not change.
7. Never edit `verification/gates.toml` or `sim-world/src/flux.rs`, never loosen a gate or a test, never run seeds 20261226 to 20261230, never tune on
   seed 20261126. Another author than the one who wrote a change checks it before it is kept.
