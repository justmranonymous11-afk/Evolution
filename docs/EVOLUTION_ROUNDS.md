# Evolution rounds: what was predicted and what happened

One entry for each experiment of `docs/EVOLUTION_BRIEF.md`, newest last. A failed prediction gets the same space as a success. Nothing here is gate
evidence unless it says so.

## 1. The biting swimmers continue (brief 5.1, plain arm), 2026-12-25
- **Question.** Does present physics hold, spread and speed up swimmers that already exist?
- **Start.** `verification/report/pilot_200k_step0b/pilot_20261128_200000.gnsz` (seed 20261128, tick 200,000, grown under older physics that paid for
  strokes). Never counts for the gate.
- **Run.** `run-world --from ... --profile v21-r2 --until-tick 208192 --threads 1`, engine of commit 89dd041; mutation rate 0.05.
  88 minutes on a crowded machine.
- **Predicted.** Share of bodies with muscle and nerve from 2.7 % to above 5 % after 8,192 ticks. Stop if below 2 %.
- **Measured** (`census census`, then `an_cens.py`):

| tick | bodies | muscle and nerve | strokers | alone faster than 1.5 | fastest alone | gate score of the 32 bodies |
|---|---|---|---|---|---|---|
| 200,000 | 5,062 | 129 (2.5 %) | 115 | 41 | 2.55 | 1.21 |
| 208,192 | 5,683 | 45 (0.8 %) | 44 | 16 | 2.82 | 1.42 |

  Mean over 8 rotated trials: v_ratio 1.40, 1.28 and 1.46 at ticks 200,704, 204,800 and 208,192; steering gain -0.20, 0.01 and 0.33 mm (positive in 2, 5
  and 7 of 8).
- **Result.** The prediction failed and the stop rule fired. The rise seen in the first 2,048 ticks (115 to 177 descendants) did not last. The gate score
  stayed level only because it tests the 32 best fitting bodies: fewer and fewer remain behind them.
- **Limits.** One world, one run. Chance alone moves the share of a family of this size by about 0.35 points in 2,048 ticks, so by roughly 0.7 in 8,192;
  the fall is 1.7 points.
- **Next.** The honest water renewal law (5.3) moves to the front; the second arm (mutation rate 0.2) needs no code and is cheap.

## 2. The same with four times the mutation rate (brief 5.1, second arm), 2026-12-25
- **Question.** Does a higher mutation rate keep or improve swimmers that already exist?
- **Start and run.** As entry 1, with `--mutation-rate 0.2`; engine of commit 0b4205f. 64 minutes on a crowded machine. Counts from `swim_parts`.
- **Stop rule.** As entry 1: stop if fewer than 2 % of the bodies have muscle and nerve after 8,192 ticks.
- **Measured.**

| tick | bodies | muscle and nerve | strokers | could bite |
|---|---|---|---|---|
| 200,000 | 5,062 | 129 (2.5 %) | 115 | 129 |
| 201,728 | 7,292 | 205 (2.8 %) | 195 | 204 |
| 204,800 | 6,128 | 70 (1.1 %) | 61 | 70 |
| 208,192 | 5,768 | 41 (0.7 %) | 35 | 38 |

  Mean over 8 rotated trials: v_ratio 1.33, 1.42 and 1.36 at ticks 200,704, 204,800 and 208,192; steering gain 0.02, 0.29 and 0.37 mm (positive in 5, 5
  and 4 of 8). One single body reached 3.46.
- **Result.** The stop rule fired again. The course is that of the plain arm: a rise for about 2,000 ticks, then a fall to the same share (0.8 % there).
  A higher mutation rate does not hold swimmers under `v21-r2`.
- **Limits.** One world, one run in each arm.

## 3. Four times the mutation rate from one cell (brief 5.2, seed 20261221), 2026-12-25
- **Question.** Do more swimmers and the first hunters appear when mutations are four times as frequent?
- **Run.** `run-world --seed 20261221 --profile v21-r2 --until-tick 80000 --threads 1`, once with `--mutation-rate 0.2` and once at the normal 0.05;
  engine of commit 0b4205f.
- **Predicted.** In one of two seeds at least 20 bodies that could bite and at least 50 bodies eaten by tick 80,000.
- **Measured** (`swim_parts` and `predation_deaths` of the series; scores are means over 8 rotated trials):

| tick | rate 0.2: muscle and nerve | strokers | could bite | eaten so far | rate 0.05: muscle and nerve | strokers | could bite | eaten so far |
|---|---|---|---|---|---|---|---|---|
| 16,384 | 76 | 1 | 1 | 0 | 1 | 0 | 0 | 0 |
| 32,768 | 212 | 13 | 39 | 12 | 13 | 1 | 0 | 0 |
| 49,152 | 463 | 59 | 186 | 22 | 39 | 0 | 18 | 0 |
| 61,440 | 337 | 101 | 68 | 41 | 128 | 1 | 83 | 0 |
| 65,536 | 258 | 52 | 104 | 63 | 118 | 1 | 88 | 0 |
| 72,704 | 169 | 33 | 20 | 65 | 190 | 2 | 152 | 0 |
| 80,000 | 106 | 21 | 8 | 65 | 156 | 3 | 131 | 0 |

| gate score at | rate 0.2: v_ratio | best single body | steering gain, positive trials | rate 0.05: v_ratio | best single body |
|---|---|---|---|---|---|
| 40,000 | 0.24 | 0.83 | -0.30 mm, 2 of 8 | 0.00 | 0.00 |
| 60,000 | 0.06 | 0.34 | 0.00 mm, 4 of 8 | 0.00 | 0.00 |
| 80,000 | 0.19 | 0.89 | 0.10 mm, 6 of 8 | 0.01 | 0.33 |

- **Result.** The prediction came true in this seed and the stop rule did not fire: 65 bodies eaten, and up to 186 that could bite. The normal rate gave
  no meal at all, and still none at tick 180,224 in the longer run of the same world. But the gain did not last: after tick 65,000 hunting all but stopped (2 more meals) and
  the number of strokers fell from about 100 to about 20. The gate needs a v_ratio above 3; the best mean here is 0.24.
- **Seen beside it.** Living carbon halved between ticks 64,512 and 69,632 (569,568 to 261,605 umol) and the population left its limit. The normal-rate
  world does the same between ticks 90,112 and 106,496 (611,821 to 255,635). The cause is entry 4.
- **Limits.** One seed, one run in each arm. Seed 20261224 is still to be done.

## 4. Why the living mass halves (saved worlds of entry 3 and of seed 20261224), 2026-12-25
- **Question.** What halves the living mass in every world looked at: seed 20261224 near tick 53,000, seed 20261221 near 67,000 (rate 0.2) and between
  90,000 and 106,000 (rate 0.05)?
- **How.** Carbon budgets of ten saved worlds, then runs of 3,000 to 14,000 ticks from the same saved worlds with one thing changed. Two readers; the
  second one tried to refute the first and changed the explanation of the heat.
- **The mass was a queue.** Before the fall 37 to 47 % of the living carbon belongs to about 2,500 heavy bodies that may not divide, because the count
  stands at its limit of 8,192. They hold it only while light brings in clearly more than a full world uses (1.25 times before, about 1.0 to 1.1 after).
  When that surplus goes, the queue empties. Without it the normal world loses 20 to 30 %, not 62 %. The carbon budget closes to 0 umol: no leak.
- **The trigger is the season.** One model year is 524,288 ticks (`protocol/src/lib.rs:7`), so 200,000 ticks are northern spring, summer and early
  autumn. The sea near the north pole goes up to 316 K, the south freezes, and light is used best at 291 K, one constant for all life
  (`sim-life/src/lib.rs:28643`). Each climate step up to midsummer (tick 131,072) costs 2 to 11 % of the light, each one after it gives some back:

| light fixed across the step at | 49,152 | 65,536 | 81,920 | 98,304 | 114,688 | 131,072 | 147,456 | 163,840 | 180,224 |
|---|---|---|---|---|---|---|---|---|---|
| seed 20261221, rate 0.05 | -7 % | -6 % | -7 % | -6 % | -6 % | -3 % | +2 % | +5 % | +7 % |
| seed 20261224, rate 0.05 | -5 % | -8 % | -11 % | -7 % | -6 % | -3 % | +2 % | +5 % | +7 % |

- **Floating bodies finish it in the fast world.** There bodies lighter than sea water went from 384 to 4,828 and shade the bed. Pairs from one start:

| start and change | living carbon at the end | same tick without the change |
|---|---|---|
| rate 0.05 at 90,112, temperatures of tick 80,000 kept | 608,910 | 270,696 |
| rate 0.05 at 90,112, floating bodies ended | 309,889, falling | 262,720 |
| rate 0.2 at 40,000, summer temperatures at once | 444,600, falling | 789,803 |
| rate 0.2 at 40,000, summer temperatures at once, floating bodies ended | 607,194, level | 789,803 |

- **What it means for hunters.** Under the same heat the world without floating bodies had 97 bodies that could bite against 36, 56 strokers against 20
  and 22 meals against 6 (means over 9,216 ticks, one noisy pair). Keeping the old temperatures kept the mass but not the hunters (119 to about 50, no
  meal). So a rich world is not enough: the bite itself has to pay.
- **What changes from now on.** Compare worlds only at the same tick. Read "bodies the income can feed / 8,192" and the light income, not living carbon.
- **Refuted on the way.** One family taking over, a used-up nutrient, a virus, dust, a climate that is still settling.
- **Prediction, written down before the result.** The normal world continued from 200,000 is back at 8,192 bodies between 215,000 and 245,000. If it
  stays below, the season does not set the level.
- **Result, the same day: the prediction failed.** The world came to 8,128 bodies at tick 231,424 and never to 8,192; no birth was refused again. The
  season does move the count (6,005 at tick 163,840, about 8,000 from 230,400 on), but not the mass: 248,676 at tick 250,000 against 611,821 at 90,112,
  and the queue is empty. Yet the sea is by then better for light than at tick 80,000 (the bodies of tick 80,000 would earn 11.5 % more in it). What
  changed is the life: bodies lighter than sea water were 37 of 8,192 at tick 80,000, 2,758 of 6,076 at 160,000, 3,850 of 7,229 at 200,000 and 5,608 of
  7,948 at 250,000. So at the normal rate too floating bodies take over, only later. The season starts the fall; that they are the reason it does not
  come back is likely; the test is below. `v_ratio` at 250,000 is 0.00 and nothing was eaten.
- **Tested the same day: floating bodies hold the mass down.** The normal world from tick 200,000 for 32,768 ticks, three times: untouched; all 3,439
  floating bodies and their spores ended, and new ones ended every 256 ticks; and as many bodies and spores drawn at random ended once.

| at tick 232,768 | untouched (232,448) | without floating bodies | same number at random |
|---|---|---|---|
| bodies | 8,008 | 8,192 | 7,965 |
| of them floating | not sampled | 10 | 5,157 |
| living carbon, umol | 244,665 | 1,052,585 | 242,869 |
| of it above what a body needs to divide | not sampled | 701,455 | 0 |
| births refused in 256 ticks | not sampled | 121,984 | 0 |
| light fixed over the whole run, umol | not sampled | 24,224,700 | 21,798,505 |
| could bite, mean of the second half | not sampled | 64 | 48 |
| eaten | 0 | 0 | 0 |

  Random loss changes nothing that lasts. Without floating bodies the world is full after at most 256 ticks and in 120 of 128 samples (lowest 7,664 bodies).
  **Do not read this as four times the life:** light brings in 11 % more, and two thirds of the carbon is the same queue of heavy bodies that may not divide.
  Outside the queue it is 351,130 against 242,869, 45 % more. Still nothing was eaten, so floating bodies are not what keeps hunters away in this world.
- **Limits.** Short windows, one pair each, two seeds; the last test is one seed, and its first arm went on losing bodies (3,552 more) while the random arm
  lost them once. Tables: `scratch/evo_tools/notes/mass_halving.md`.

## 5. Is fat too cheap? (brief 5.6), 2026-12-25
- **Question.** Does floating on fat cost less in the model than in real organisms, by more than a factor of two?
- **How.** Tissue of all bodies in five saved worlds, income and losses over 512 ticks at tick 250,000, and measured numbers from the literature. Two
  readers; the second tried to refute the first. No engine change and no new world.
- **Measured.** Floaters are 18 % fat by volume; about 13 % is the least that floats. Without the fat they would weigh 1048 kg/m3. Real lanternfish that
  float on wax have 15.6 % fat in fresh mass, about 18 % by volume, so the lift is right.
- **Compared with real tissue, per volume.** Carbon in fat: 6 times muscle, 9 to 30 times algae; the model has 1. Upkeep of fat: 0.35 of muscle, or none
  for a pure store; the model has 1.
- **Result.** Model price divided by real price over a life: 0.46 to 1.77 at the mean age at death (4,426 ticks), 0.30 to 2.75 from early starvation to
  old age. No direction is established, so nothing is changed.
- **Not fat alone.** The model gives every tissue the same carbon and nearly the same upkeep. Jelly is 10 to 20 times too dear, nerve upkeep far too cheap.
- **Seed 20261224 cannot answer for floaters.** The pair of entry 4 (summer temperatures at once, with and without floating bodies, 9,216 ticks from tick
  40,000) was repeated there. That world had no floating body at tick 40,000 and only two were ever removed: both arms are bit-identical up to about tick
  45,600 and end alike (244,579 against 242,341 umol). Not a confirmation and not a refutation.
- **Limits.** Sources were read as search extracts only. The upkeep ratio comes from people. The sum uses the model's own ratio of upkeep to building
  (about 10 to 1). One seed.
- **What would reopen it.** Measured carbon and upkeep of storage fat and of ordinary tissue in the same small water organism. How many bodies float after
  a trial is not a reason.

## 6. The fast world to its end (entry 3 continued to 200,000), 2026-12-25
- **Question.** Do the hunters of the world with four times the mutations last, and does it reach the gate?
- **Run.** Entry 3, rate 0.2, continued from its checkpoint to tick 200,000 with the engine of commit fcaf418 (same state hashes; both builds are
  in its `run.json`). Its twin at the normal rate is finished as well.
- **Predicted** (brief 5.2). About 8 separate origins of bodies that swim and bite in 200,000 ticks. No number was given for the gate score.
- **Measured.**

| tick | rate 0.2: bodies | strokers | could bite | eaten so far | v_ratio | rate 0.05: bodies | eaten so far | v_ratio |
|---|---|---|---|---|---|---|---|---|
| 100,000 | 5,689 | 16 | 12 | 78 | 0.20 | 8,192 | 0 | 0.01 |
| 120,000 | 5,040 | 6 | 7 | 87 | 0.01 | 6,822 | 0 | 0.01 |
| 140,000 | 4,703 | 24 | 25 | 148 | 0.18 | 6,107 | 0 | 0.03 |
| 160,000 | 4,623 | 21 | 28 | 212 | 0.21 | 5,984 | 0 | 0.00 |
| 180,000 | 4,898 | 26 | 17 | 302 | 0.15 | 6,178 | 0 | 0.00 |
| 200,000 | 5,736 | 8 | 0 | 313 | 0.12 | 7,229 | 0 | 0.00 |

  Counts are from the sample nearest to the tick (at most 1,000 ticks away), scores from the tick itself.
- **Result.** Hunting came back after tick 123,000 and stopped again: no meal after tick 188,416, and no body that could bite in nine of the last ten
  samples. The gate is far away: the best score in 200,000 ticks is 0.24, the bar is 3. More mutations make hunters more often; they do not keep them.
  At the end 4,932 of 5,736 bodies float.
- **What it means.** In this seed the mutation rate alone is not enough. Something has to make the first weak stroke worth its price, so 5.3 is next. A run at 0.2 stays
  useful as the faster test bed for it.
- **Not counted.** The separate origins of the prediction were not counted, so that part is open.
- **Limits.** One seed, one run in each arm.

## 7. A volcanic eruption on a living world, with an untouched twin (seed 20261224), 2026-12-25
- **Question.** What does the great eruption of Gate 2D do to a world with evolved life, and does life come back?
- **Run.** `run-world` from one saved world (tick 40,000, 8,192 bodies), once with `--scenario lip`, once without, both 262,144 ticks to tick 302,144.
  Profile v21-r2. The lava flows and gives off gas until about tick 137,000; the haze is gone by 200,000.
- **Measured** (twin without eruption / world with eruption).

| tick | bodies | living carbon, umol | mean temperature, K | carbonate saturation | light at the surface |
|---|---|---|---|---|---|
| 40,960 | 8,192 / 8,192 | 468,202 / 470,063 | 288.4 / 288.4 | 3.05 / 3.05 | 1.00 / 1.00 |
| 65,536 | 6,814 / 5,083 | 244,878 / 186,227 | 288.1 / 285.2 | 3.07 / 1.32 | 1.00 / 0.79 |
| 98,304 | 4,651 / 2,392 | 180,930 / 88,686 | 285.6 / 271.2 | 3.09 / 0.66 | 1.00 / 0.57 |
| 131,072 | 3,701 / 446 | 141,523 / 17,781 | 281.5 / 255.0 | 3.11 / 0.45 | 1.00 / 0.41 |
| 139,264 | 3,559 / 63 | 137,290 / 2,429 | 281.5 / 255.0 | 3.11 / 0.45 | 1.00 / 0.43 |
| 163,840 | 3,611 / 1,488 | 137,493 / 53,855 | 277.7 / 261.5 | 3.10 / 0.40 | 1.00 / 0.96 |
| 229,376 | 4,637 / 2,187 | 174,488 / 86,179 | 272.8 / 271.8 | 3.04 / 0.39 | 1.00 / 1.00 |
| 302,144 | 4,508 / 2,467 | 169,296 / 96,530 | 270.7 / 275.2 | 3.00 / 0.38 | 1.00 / 1.00 |

- **Result.** The haze dims and cools the world by 26 K against the twin. At the lowest point 63 bodies are awake where the twin has 3,559 (1.8 %). Then life
  comes back, but only half way: in the last 32,768 ticks it has 51 % of the twin's bodies, 54 % of its living carbon and fixes 59 % as much carbon.
  The level is flat for the last 60,000 ticks, although light is back and the world is by then 4.5 K warmer than the twin.
- **The order of the spec is there.** Haze and cooling first, then warming by carbon dioxide (9 times the twin's at the end), 24 % less oxygen in the air
  than in the twin, and sour water (saturation 0.38 against 3.00).
- **Where the return came from.** About 65,000 dormant spores were there all the time, the bank never fell below 64,000 in the samples. That they carried
  the return is likely, not tested. What holds life at half is open; the sour water and the carbon dioxide are still there, so they come first.
- **Hunters.** `v_ratio` at 302,144 is 0.00 in both. In all 262,144 ticks 3 bodies were eaten in the twin and none in the world with the eruption.
- **Not the gate.** Gate 2D asks for 12 pairs from the finally chosen physics. This is one pair on a development seed.

## 8. Water renewal at the body surface (brief 5.3), written 2026-12-25 before any run with the law on
Everything down to "Measured" was fixed before the law ran once. All forecasts are sums on the recorded movements of `v21-r2` worlds ("off line").
- **Question.** Does an honest, fully paid stroke earn its price when water that passes a body feeds it, whatever moves the water?
- **What changed against the brief, openly.** The filter as the brief wrote it (driven bodies on the bed of 20261221 at 80k, at least +10 %) FAILS by the
  off-line sum: about -3 %. A driven body on the bed moves 8 mm/s back and forth but travels only 0.8 mm/s. Paying the 8 mm/s would have been a hidden
  reward for wriggling. So the claim for the bed is dropped. The narrower claim tested here: **bodies floating at the surface**. The brief had it the wrong
  way round ("only on the sea bed").
- **The law** (`sim-life/src/renewal.rs`, switch `use_water_renewal`, profile `v21-r3` = `v21-r2` plus this switch; water only). U is the lasting speed of
  the water past the body: a mean of the velocity vector over about 4 s, at most 50 mm/s.
  `rel(U) = 0.026343 + 7.93012 * sqrt(sqrt(U^2 + 0.0015^2))`, uptake factor `(0.65 + 0.35 * base_shading) * rel(U)`, clamps 2.5 and 3 as before.
  Still water 0.33, 5 mm/s 0.60, 15 mm/s 1, 50 mm/s 1.80. No lower limit 0.55 any more. A body on the bed also gets the water that flows by at its height
  (law of the wall); an anchored one the same with its canopy height.
- **Constants and where they come from. Never refitted.**

| what | value | source |
|---|---|---|
| form 2 + 0.6 Re^1/2 Sc^1/3 | | Froessling; Ranz and Marshall (search extract) |
| viscosity of sea water, about 20 C | 1.05e-6 m2/s | textbook, from memory |
| diffusivity of nitrate | 1.6e-9 m2/s | Li and Gregory 1974, from memory |
| body size | 14 mm | median body of our worlds, measured |
| turbulence | 1e-7 W/kg, acts like 1.5 mm/s | between open ocean and coast (extract, PMC7143741); Delichatsios and Probstein 1975, from memory |
| speed at which the factor is 1 | 15 mm/s | our choice: the free current of the worlds is 18 to 21 mm/s |
| speed above which uptake stops rising | 50 mm/s | seaweed, 4 to 6 cm/s, Hurd and Pilditch 2011 (extract) |
| averaging time | 4 s | own flow calculation: the layer follows with 3.4 s at 15 mm/s and 7.9 s at 5 mm/s, about half of that in speed |

- **The second change, named openly: a cure of the mixing at the surface.** Turbulence kept its full strength up to the surface and pushed floating bodies
  down again and again; the way back up counted as 13 to 42 mm/s of slip (the riddle in brief 5.3). Eddies end at a surface, so the mixing now fades to zero
  there as it already does at the bed. It rests on physics alone (light bodies rise about 40 times faster than such mixing can carry them down), but it decides the result:
  without it driven floaters gain nothing. So it also runs alone (`MODS=lid`, uptake as in `v21-r2`).
- **What the law may see.** Position, shape, anchoring, current and settled velocity. No force, command, muscle, nerve or own speed; a test compares two
  bodies with equal slip, one stroking, to the last bit.
- **Predicted.**
  - A. Filter: `payoff ride` with `drive 3`, `TREAT=mus`, 256 untouched ticks, 256 treated ticks, then 512 counted. Income from light net of the strokes, driven
    against undriven. Floaters of the fast world at 80k (20261221, rate 0.2) +50 % (accept 30 to 70); of 20261221 at 200k +23.5 % (accept 13 to 35).
    Bed, against the same pair under `v21-r2`: 20261221 at 80k -3, at 40k -3, 20261224 at 40k +0.5, 20261221 at 200k -6 % (each within 6), fast world
    +15 % (within 8). Outside these ranges: look for an error first. Then 2,048 ticks for the young.
  - B. The cure alone on the same two worlds: the time driven floaters spend at the surface rises from 12 to about 45 %, the total income of floaters changes by less than 3 %.
  - C. Selection, 8,192 ticks, arms `v21-r2`, cure alone, `v21-r3`, from the fast world at 80k and 200k, rate 0.2. Counted: travellers (paid for a
    stroke in the last 512 ticks, lasting speed of at least 2 mm/s, not in mid-water). About 6 at the start.
  - D. Only after a pass of C: from one cell to 80,000 ticks at rate 0.2, seeds 20261221 and 20261224. No 40,000-tick run at rate 0.05: too few mutants.
  - Income without strokes against `v21-r2`: 0.75 to 0.86 in young worlds, 1.05 at 40k, 0.97 at 80k, 0.80 at 200k, 0.66 in the fast world; floaters at
    rest 0.40 to 0.42.
- **Stop 5.3 if** floaters gain less than +10 % net in either world; or driven floaters have less than 95 % of the young of the undriven; or, in C, `v21-r3`
  ends in both starts with fewer than 20 travellers and less than 1.5 times those of `v21-r2`. D stops if the world dies out or bodies or income stay
  below 60 % of `v21-r2` from tick 20,000 on. Chance given to a pass of C beforehand: 25 % (a guess).
- **Known gaps.**
  - A floater wriggling on the spot is underpaid by about 5 to 9 % (it would be worth 1 mm/s). Single beating limbs are not modelled.
  - A partly emerged body drifts slower than the water. That gives resting floaters some unearned flow and works against swimmers.
  - Body size is left out: the supply of a patch of skin goes as Sh / d. Light and nutrient are still multiplied.
  - With ten times the turbulence (1e-6 W/kg) the forecast for floaters is +27 and +9 % instead of +50 and +23.5 %, so the second world would miss the
    bar. Both are reported, nothing is changed.

### 8a. Measured: the filter (A) and the cure alone (B), 2026-12-25, engine of commit 587a557
- **Command.** `TREAT=mus WARM=256 SKIP=256 MODS=renew|lid|none payoff ride WORLD none base|drive 3 512 OUT.tsv`, then `an_renew.py BASE ARM [R2BASE R2ARM]`.
  Standard errors from drawing whole cells again. Bodies that lived through at least 94 % of the count in both runs, as in the forecast.

| world | class | bodies | lasting speed, mm/s | light income of driven bodies, net of the strokes | forecast (accepted) | |
|---|---|---|---|---|---|---|
| 20261221, rate 0.2, 80k | floating | 132 | 1.3 to 5.0 | **+22.4 % (se 4.5)** | +50 (30 to 70) | outside, too low |
| 20261221, 200k | floating | 451 | 0.7 to 3.3 | **+14.4 % (se 2.3)** | +23.5 (13 to 35) | inside |
| 20261221, 80k | bed, against `v21-r2` | 1,007 | 0 to 0.8 | -5.3 % (se 2.2) | -3 (-9 to 3) | inside |
| 20261221, 40k | bed, against `v21-r2` | 385 | 0 to 0.7 | -5.7 % (se 2.7) | -3 (-9 to 3) | inside |
| 20261224, 40k | bed, against `v21-r2` | 94 | 0 to 0.6 | -9.6 % (se 4.5) | +0.5 (-5.5 to 6.5) | outside, few bodies |
| 20261221, 200k | bed, against `v21-r2` | 158 | 0 to 0.7 | -3.5 % (se 4.6) | -6 (-12 to 0) | inside |
| 20261221, rate 0.2, 80k | bed, against `v21-r2` | 72 | 0 to 7.0 | +10.6 % (se 5.0) | +15 (7 to 23) | inside |

- **The search for an error, as promised.** (1) `payoff flip`: the same world takes its next ecology step once with the law and once with the old uptake. Floating
  bodies (2,974) earn 0.428 of the old income; the mean of their factors is 0.434. The law is applied as written. (2) The forecast of +50 used an
  imitation of the cure. The same sum on the movements of the engine's own cure gives +39 % (the second world +17). (3) The law is hard on floaters at rest: 31 % of them
  die in the 512 ticks, 18 % of the driven ones, and the ones that die have the least flow (0.93 against 1.28 mm/s). Counting only bodies that lived makes the driven
  look less good. On the bodies that lived, the sum gives +25 % and the engine +19 %. With the dead counted for the time they lived (a count
  added after the result was seen) the gain is +33.7 % (se 6.9) and +16.5 % (se 2.4). No error was found; the forecast was too high.
- **Cure alone.** Floating muscular bodies are at the surface 43 and 50 % of the time (9 and 10 % before; forecast 12 to about 45 %). Income of floaters
  -3.3 % (se 0.4) and -1.7 % (se 0.5), all free bodies +0.4 and +1.2 % (forecast: less than 3 %; the first floater figure misses it by a little). Driven floaters gain nothing under the cure alone: -0.3 % (se 1.0)
  and -1.2 % (se 0.4). So the gain comes from the law.
- **The price of the law.** Light income of all free bodies against `v21-r2` over the 512 ticks, deaths included: 0.96 (80k), 0.88 (40k), 0.76 (20261224, 40k), 0.65 (200k)
  and 0.56 (fast world). These worlds grew under the old uptake and now go hungry.
- **Young, 2,048 counted ticks.** Driven floaters have 180 young against 39 (fast world, 80k) and 469 against 333 (141 %, se 19). Net income +21.2 % (se 4.4)
  and +14.6 % (se 3.0). Few bodies live that long under the law: a third of the undriven floaters.
- **Weak strokes** (command 0.3 instead of 3; off-line sums +16 and +9 %): +3.6 % (se 2.4) and +4.6 % (se 1.2). The first weak stroke earns little.
- **Stop rules of A.** Not fired: both worlds are above +10 %, and driven floaters have more young, not fewer. The second world is only 1.9 standard errors above the bar.

### 8b. Measured: selection (C), 8,192 ticks, 2026-12-25
- **Command.** `MODS=none|lid|renew payoff travel WORLD none 8192 1024 OUT.tsv`; starts are the world of entry 3 at 80,000 and at 200,000 (rate 0.2). Nothing is driven here.

| arm | travellers each 1,024 ticks, start at 80k | bodies at the end | start at 200k | bodies at the end |
|---|---|---|---|---|
| `v21-r2` | 11, 7, 5, 7, 3, 2, 3, 2, **4** | 6,333 | 0 in all samples, **0** | 5,695 |
| cure alone | 13, 8, 1, 5, 9, 3, 3, 9, **15** | 6,454 | 0, 0, 0, 0, 1, 1, 2, 1, **0** | 5,678 |
| `v21-r3` | 15, 17, 20, 30, 34, 60, 45, 40, **28** | 6,331 | 0, 1, 0, 0, 0, 0, 0, 0, **1** | 4,240 |

- **Result.** The stop rule needs a failure in both starts. It did not fire: from 80k the law ends with 28 travellers against 4 (7 times), and 196 bodies paid for
  strokes against 40. From 200k there was nothing to select: no traveller at the start, none came.
- **But not where the filter pointed.** All 28 live on the bed. Those at the surface died out (3, 5, 2, 7, 2, 1, 0, 0, 0). So the claim for floating bodies is not confirmed by
  selection. In this world driven bed bodies travel 7 mm/s, ten times more than in the normal worlds, and there the bed pays too (+10.6 %).
- **Few families.** The 28 come from 4 bodies of the start, 20 of them from one (48 of 60 at the peak). The number falls since tick 85,633. One family that does well by chance would look
  much the same; one world and one run cannot tell.
- **Part of it is the cure.** The cure alone ends with 15.
- **Not yet animals that swim.** `score-worlds` at the end: v_ratio 0.06 (`v21-r2`), 0.10 (cure), 0.11 (`v21-r3`); the gate asks for 3. No body was eaten under the law.
- **What it means.** The law makes an honest full stroke pay, at the surface and on the bed of one world, and it does not feed a stroke that goes nowhere. It
  is not a proof that swimming evolves. The chance given beforehand to a pass was 25 %; this is the weakest kind of pass, one start of two.
- **Next.** Cheap first: C again from another start (tick 60,000 or 70,000 of the same world, or another seed), to see whether more than one family gains. Then D, from one
  cell to 80,000 ticks at rate 0.2, seeds 20261221 (its `v21-r2` twin exists, entry 3) and 20261224 (its twin at 0.2 must be run too):
  `run-world --seed 20261221 --profile v21-r3 --mutation-rate 0.2 --until-tick 80000 --threads 1 --save-every 4096 --sample-every 1024 --score-every 20000`.
- **Limits.** One seed for the floaters and for C. The worlds grew without the law and lose 4 to 44 % of their light income when it starts, so C mixes hunger
  with selection. A new measured gap: a body of pure fat (16 % above the water) lags behind the water by 3.6 mm/s and gets that flow for nothing; at
  1,008 kg/m3 it is 0.8 mm/s.

### 8c. Review: two corrections to the averaging, and the filter by a second route, 2026-12-26
Both corrections close a way in which a stroke that goes nowhere was paid. No constant changed.
- **1. The limit was laid on the wrong thing.** Entry 8 says: a mean of the velocity vector over about 4 s, at most 50 mm/s. The code first cut every single tick to 50 mm/s and then took
  the mean. That cuts the fast part of a stroke and not its slow way back. One tick at 100 mm/s forward and five at 20 mm/s back end where they began, and were paid 2.3 times as much as
  rest (measured in a test). Now the mean is taken first and the limit is laid on the mean.
- **2. Swimming against a wall was paid like travel.** At a cell edge that cannot be passed (land or a shoal behind it) the engine puts a body 2 cm back. The law left that tick out and
  kept the mean. So a body could swim the same 2 cm for ever: 5 mm/s against the edge gave 1.80 times the uptake of rest, exactly as much as real travel. Now the body loses its lasting speed
  towards the edge when it is stopped, and gets 1.24 times (tests). A body that the current presses against the edge keeps its flow. A body put back in its first tick starts at rest.
- **Looked for and not found.** Closed strokes of all shapes (4 to 16 ticks long, 1 to 3 of them fast, up to 50 mm/s, straight or while the body turns once in 2 or 8 s) pay at most 5 %
  more than rest. A body that swims in circles gets less than on a straight way. Stored between two ecology steps and loaded, a world goes on bit for bit the same.
- **What is left, small.** The memory of a newborn cell or of a body just let go from the bed starts empty. In its first 4 s a usual stroke on the spot (8 to 14 mm/s rms) pays 3 to 8 % more
  than rest, a very hard one more; a body that let go and held on again every second would get 33 % (sums, not runs). In the filter less than 0.4 % of the counted time belongs to such young memories.
- **The filter by a second route.** Another program, written for the review, with its own copy of the law. The same start runs twice; a random half of the muscular bodies strokes in the first
  run and the other half in the second, so driven and undriven bodies share one world. 256 ticks untouched, 256 treated, 512 counted, command 3. Net of the strokes, bodies that lived.

| world | class | bodies | lasting speed, mm/s | law as in 8a | **law as corrected** | cure alone | 8a (law) |
|---|---|---|---|---|---|---|---|
| 20261221, 200k | floating | 837 | 0.7 to 3.1 | +14.4 % (se 2.0) | **+14.7 % (se 2.0)** | -1.9 % (se 0.3) | +14.4 % (se 2.3) |
| 20261221, rate 0.2, 80k | floating | 235 | 1.5 to 5.7 | +16.0 % (se 4.1) | **+15.5 % (se 4.2)** | -4.6 % (se 0.8) | +22.4 % (se 4.5) |
| 20261221, 200k | bed | 323 | 0 to 0.7 | -8.9 % (se 2.0) | **-5.3 % (se 1.7)** | -5.2 % (se 1.2) | other comparison |
| 20261221, rate 0.2, 80k | bed | 139 | 0 to 5.7 | +11.2 % (se 4.3) | **+5.0 % (se 4.5)** | -5.0 % (se 1.3) | other comparison |

- **Reading.** The normal world is confirmed. In the fast world the sign is confirmed and the size is lower than in 8a; +15.5 % is only 1.3 standard errors above the bar of +10 %. The gain
  comes from the law and not from the cure. On the bed of the fast world a gain is not shown. Weak strokes (command 0.3, law as in 8a): +2.5 % (se 2.4).
- **The law is applied as written.** Income of single bodies in one ecology step against `v21-r2` from the same state, against the factor worked out by the second program: 2 worlds, 8,884
  bodies with enough income to tell, none off by more than rounding.
- **Is the paid way the real way?** All muscular bodies stroking, 520 ticks, two worlds: over windows of 128 ticks the velocity the law sees was added up and compared with where the body
  really went. At the surface and on the bed (24,843 windows) both agree: mean factor 1.0000, never more than 3.3 % too much, with and without strokes. In mid-water they differ in height only,
  because eddies carry a body together with its water. That is no flow past the body and is rightly not counted.
- **The swim test of the gate does not see the law.** It runs in still water with a fixed income, the same under `v21-r2` and `v21-r3`. So the law cannot lift a score by paying for speed there.
- **Another gap, against swimmers.** Floating bodies that the current presses against such an edge (9 and 15 % of the floating ones that do not stroke) have a mean factor of 0.77 and 0.87, the others 0.41
  and 0.47. It is a gain for doing nothing. Without these bodies the gain of the driven ones is +18.1 % (se 2.0) and +20.4 % (se 4.3).

### 8d. Selection (C) again, from two other starts, written 2026-12-26 before the runs
- **Why.** 8b was measured before the corrections of 8c, one start of two passed, and one family led it.
- **Starts.** The world of entry 3 (20261221, rate 0.2) at tick 40,000 and at 160,000. Bodies that pay for strokes there within 128 ticks: 36 and 34. At 120,000 there are only 9, so
  that start could tell little and is left out. Arms and command as in 8b, engine as corrected.
- **What counts as a confirmation.** In a start: at the end at least 20 travellers under `v21-r3`, at least 1.5 times those of `v21-r2` and more than under the cure alone, from at least 3
  bodies of the start, none of them with more than half of the travellers. The stop rule of entry 8 stays: 5.3 ends if `v21-r3` ends in both starts below 20 and below 1.5 times `v21-r2`.
- **Added while the arms without the law were running, before any result with it.** The start of 8b at 80,000 once more under the corrected law, to see how much one run says.
- **My forecast.** One start of two or none; a confirmation in both has a chance of about 10 % (a guess). Travellers that push against an edge are counted apart.
- **Measured.** Travellers each 1,024 ticks; the mean leaves out the first sample, which is the start. "Families" are bodies of the start with travellers among their offspring.

| start | arm | travellers | mean | end | families at the end (largest) | families in all samples | paid for strokes at the end | bodies at the end |
|---|---|---|---|---|---|---|---|---|
| 40,000 | `v21-r2` | 6, 18, 4, 8, 7, 14, 21, 6, 6 | 10.5 | 6 | 4 (2) | 47 | 98 | 8,192 |
| 40,000 | cure alone | 6, 2, 5, 7, 2, 10, 12, 3, 16 | 7.1 | 16 | 15 (2) | 45 | 71 | 8,192 |
| 40,000 | `v21-r3` | 9, 4, 11, 14, 11, 17, 16, 5, 13 | 11.4 | **13** | 11 (2) | 63 | 86 | 8,192 |
| 160,000 | `v21-r2` | 1, 1, 6, 4, 5, 5, 2, 5, 0 | 3.5 | 0 | 0 (0) | 11 | 28 | 4,857 |
| 160,000 | cure alone | 2, 1, 2, 6, 3, 3, 0, 4, 1 | 2.5 | 1 | 1 (1) | 11 | 29 | 4,884 |
| 160,000 | `v21-r3` | 5, 6, 5, 11, 11, 15, 9, 14, 6 | 9.6 | **6** | 3 (3) | 14 | 82 | 3,970 |
| 80,000 again | `v21-r3` | 16, 17, 13, 31, 33, 37, 43, 30, 33 | 29.6 | **33** | 5 (23) | 19 | 189 | 6,186 |

- **Result: not confirmed, in neither start.** `v21-r3` ends with 13 and 6 travellers; 20 were asked for. From 40,000 it also ends below the cure alone. The stop rule does not fire by its
  letter (13 is 2.2 times 6, and 6 is more than 0), but the count jumps between 4 and 21 under `v21-r2` alone, so one last sample says little. The means say: 1.1 times from 40,000, 2.7 times from 160,000.
- **The fair start shows nothing.** From 40,000 the law costs no income (light +6 % against `v21-r2`), so hunger does not disturb the test, and there paid travel gains nothing. All three arms are at the
  limit of 8,192 bodies there, which probably weakens selection of every kind.
- **Where the law brings hunger, muscles hold on better.** From 160,000 the light income falls by 26 %, and bodies with muscle and nerve end at 94 against 28, but 40 of the 77
  travellers counted there in all samples come from one body of the start.
- **The start of 8b, again.** 33 travellers instead of 28, so the correction of 8c did not make that result. But it is the same world and again few families: 5, one of them with 23 of 33. By the marks above
  (no family with more than half) it would not count as a confirmation. They lie on the bed, one is anchored. At the surface there were 21 at tick 83,585 (14 of all 31 had pushed against an edge) and none from 85,633 on.
- **Travellers have no clear gain in young.** Young per body and 1,024 ticks, travellers against all others under `v21-r3`: 0.45 against 0.89, 0.55 against 0.46, 0.61 against 0.52. Under `v21-r2`: 0.75 against 0.66, 0.39 against 0.34.
- **Swim score at the end** (`score-worlds`): 0.28, 0.26, 0.35 from 40,000; 0.24, 0.22, 0.21 from 160,000; 0.55 from 80,000. The gate asks for 3. No arm steers
  towards light: the directed gain stays within 0.002 of zero.
- **Checked.** The machine restarted in the middle of two arms; run again from the start, they gave the same rows as before, number for number.
- **What it means.** The law is honest, and a full stroke pays its price at the surface. Selection does not use that yet: the first weak stroke earns 2 to 5 %, and few bodies stroke at all.
- **Marks for D, written before any run from one cell.** Bodies that stroke (`strokes` in the series), mean from tick 40,001 to 80,000: 38 in the `v21-r2` twin of 20261221, 9 in that of 20261224, both at
  rate 0.2. D counts for the law only if both `v21-r3` worlds have at least twice as many; the score of the gate is reported beside it. My forecast: 15 % that both do, 5 % that a score of 3 is seen (guesses).
- **Are the runs from one cell worth their time?** Yes, once and only to 80,000: two to four hours each on one core, both twins exist, and it is the only test without the hunger of worlds that grew up under
  the old uptake. If D misses its marks, 5.3 should be closed.
- **What to look at in D first.** The `v21-r2` twin of 20261224 had a wave of strokes by itself: 306 bodies at tick 25,600, still 24 at 40,960 (swim score 2.30 at 40,000, away from the light), 4 at 45,056.
  Does the law hold that wave? The same question can be asked cheaper with step C from its stored world at 40,000 (about 40 minutes for three arms; not done).

### 8e. The runs from one cell (D), 2026-12-26, and the end of 5.3
- **Runs.** The commands and marks of 8d, engine of commit fe1b163, both to tick 80,000. Audits clean. State hashes 4f41a6a014bcca7e (20261221) and 2f289e71c3b7d0af (20261224).

| tick 40,001 to 80,000, mean | 20261221 `v21-r3` | its `v21-r2` twin | 20261224 `v21-r3` | its `v21-r2` twin |
|---|---|---|---|---|
| bodies that stroke (mark: 76 and 18) | **14.9** | 38.3 | **30.6** | 8.6 |
| bodies that could bite | 4 | 67 | 26 | 0.3 |
| eaten by tick 80,000 | 1 | 65 | 18 | 0 |
| bodies | 5,871 | 7,970 | 5,620 | 6,308 |
| most strokers in any sample (tick) | 253 (15,360) | 101 (61,440) | 55 (21,504) | 306 (25,600) |
| gate score at 80,000 (steering gain) | 0.38 (-3.8 mm) | 0.19 (0.1 mm) | 0.63 (-0.3 mm) | 0.03 (0.0 mm) |

- **Result: the marks are missed.** One world of two has twice the strokers of its twin (3.6 times), the other has 0.4 times. Both were needed.
- **What the four runs say together.** Swimmers and hunters come and go in single families, in each world at another time, with and without the law. Between two runs of the same seed under two laws the numbers differ
  by 3 to 200 times in either direction, so one run for each arm can show only very large effects. Any later test from one cell needs several runs in each arm, or a measure taken from many families.
- **Stop rule for hunger: not reached.** Light income was 0.78 to 1.15 of the twin and bodies 0.68 to 1.00, measured in steps of 8,192 ticks (the rule: below 0.60).
- **5.3 is closed.** The law stays in the engine as honest physics, tested, behind its switch and off (`v21-r3`). It is not part of any profile that counts.
- **What may reopen it.** Entry 9 and the study after it look at a switch in the engine at muscle 0.02, which decides how fast a body sinks. It acted in all runs above, in both arms. If it is replaced by one law for all
  bodies, the filter A may be repeated under that law; that needs its own marks.

## 9. Four times the mutation rate, second seed (brief 5.2, seed 20261224), 2026-12-26
- **Run.** `run-world --seed 20261224 --profile v21-r2 --mutation-rate 0.2 --until-tick 80000 --threads 1`, engine of commit f633819, 100 minutes. The normal rate is `w1_control`, whose
  series begins at tick 40,000 (`swim_parts` were not counted then, so only the scores and the meals can be compared).
- **Predicted** (entry 3): in one of two seeds at least 20 bodies that could bite and at least 50 eaten by tick 80,000. Seed 20261221 met it. This seed did not: at most 3 could bite, none was eaten.
- **Measured.**

| tick | bodies | living carbon, umol | muscle and nerve | strokers | could bite |
|---|---|---|---|---|---|
| 16,384 | 8,192 | 348,742 | 50 | 9 | 0 |
| 20,480 | 8,192 | 367,106 | 98 | 47 | 0 |
| 25,600 | 8,192 | 452,106 | 430 | **306** | 2 |
| 28,672 | 8,192 | 463,292 | 411 | 257 | 2 |
| 32,768 | 8,192 | 439,001 | 208 | 50 | 3 |
| 36,864 | 7,566 | 249,896 | 46 | 18 | 0 |
| 40,960 | 7,293 | 246,885 | 57 | 24 | 0 |
| 61,440 | 6,427 | 222,379 | 156 | 14 | 0 |
| 80,000 | 5,624 | 197,318 | 111 | 3 | 0 |

| gate score at | v_ratio, mean of 8 directions | best single body | steering gain | directions with a gain | bodies tested |
|---|---|---|---|---|---|
| 20,000 | 0.15 | 0.31 | -0.33 mm | 2 of 8 | 4, looser group |
| 40,000 | **2.38** | 3.38 | **-21 mm** | 0 of 8 | 27, strict group |
| 60,000 | 0.04 | 0.62 | -0.06 mm | 4 of 8 | 32, looser group |
| 80,000 | 0.03 | 0.43 | 0.00 mm | 4 of 8 | 32, looser group |

- **Result.** A wave of slow strokers rose by itself and broke, and a small fast group followed it. 306 of 8,192 bodies paid for strokes at tick 25,600, three times as many as at any tick of the other seed, and 50 were left at tick 32,768. The
  strokers fell before the living carbon did (it halves between 32,768 and 36,864, a cause known from entry 4), so the halving is not the first cause.
- **Correction, 2026-12-26 08:30: the wave and the fast group are two things.** The same stretch was computed again with a score every 5,120 ticks (`r2_s24_wave`; the state at tick 40,000 is the same, bit for bit).
  The bodies of the wave were slow, and few of them pass the entry conditions of the test: 0.40 at 15,360 (9 bodies), 0.48 at 25,600 (8 bodies), 0.39 at 30,720 (11), 0.09 at 35,840 (4). The number of strokers
  fell to 7 at tick 37,376 and rose again to 34 at 39,424. That second, small group is the fast one: 2.38 at 40,000 (27 bodies) and 2.12 at 40,960 (17 bodies, best body 3.05). 4 strokers were left at 45,056.
- **The fast group is close to the bar of 3 and steers away from food**, in all 8 directions, by 21 mm at 40,000 and by 15 mm at 40,960. So have the 32 bodies of the world of entry 8 under `v21-r3` at tick 20,000
  (0.73, best body 4.03, -2.3 mm, 0 of 8). The slightly negative gain at 25,600 is not the wave's: it is one single body (-8.6 mm) of the line from which the fast group came later; the wave's own bodies score 0.
- **Answered in entry 10:** who they were, whether strokes paid them, what ended the two groups, and why they steer away. They are three separate families, and only the fast group steers at all.
- **Limits.** One run. It has another mutation rate than the present physics, so its scores do not count for the question.

## 10. Who the swimmers were, what ended them, and why nobody steers (worlds of entries 8 and 9), 2026-12-26
- **Question.** Who were the strokers of entry 9, did strokes pay them, what ended them, why does the fast group steer away from food, and what follows for the next step?
- **How.** Stored states of three worlds at the fast mutation rate; two runs computed again with every birth written down (state hashes equal to the first runs). No change to the engine. Tools: `wave_who`, `wave_pay`,
  `wave_steer`, `wave_next`, and `wave_refute`, written to break the results of the first three. What it broke is listed below.

**Who they were.** Three families, each from ONE birth. New first strokers arise all the time (177 origins in the first 41,000 ticks of 20261224, 262 in 20261221), but only these three became large groups.

| group | world | founder, tick | share of the strokers | body | where | end point after 8 s against a still twin | price per tick |
|---|---|---|---|---|---|---|---|
| A, the wave | 20261224, 20,480 to 30,720 | 28283, 16,352 | 69 to 89 % | 5 parts, muscle 0.06, nerve 0.015 | 62 to 82 % on the bed | 0.2 to 2 mm | 5 to 26 uJ |
| B, the fast group | same, 38,400 to 40,960 | 113931, 36,760 | 67 to 81 % | 7 parts, muscle 0.19, nerve 0.14 | 71 to 94 % in mid-water | 49 to 78 mm | 790 to 1,210 uJ |
| C, `v21-r3` | 20261221, 14,336 to 25,600 | 54144, 11,736 | 59 to 82 % | 7 to 13 parts, muscle 0.035, nerve 0.07 | 76 to 94 % in mid-water | 1 to 2 mm | 4 to 13 uJ |

- B does not come from the wave: no gene of A's founder is found in it. Its line was there beside the wave, as single bodies.
- **How a body comes to stroke.** Muscle, nerve and drive are needed together. About a quarter of all bodies carry two of the three and pay nothing for it; one mutation adds the last one (0.25 to 0.31 % of the births of
  parents that lack only the nerve). So the way in is open. What is rare is a family that lasts.

**Did strokes pay?** Each body lived several times, with and without strokes.
- A and C: nothing to be seen (A -4.4 %, se 2.5, and +0.1 %, se 2.4; C -3.8 %, se 5.1, and +6.2 %, se 6.8 of income). An effect below about 5 % in A and 12 % in C could not have been seen.
- B: yes, for a while. Income +35 % in 1,024 ticks at tick 38,400, nearly all from hanging higher in the light. At 40,000 the gain (7.5 umol in 1,000 ticks, se 3.4) no longer covers the price for certain (9.1, se 0.2, of an income of 55). This is one family, 11 to 27 bodies in 3 to 5 cells.
- For other body plans it does not hold. Full strokes given to every body with muscle change the income in mid-water by -14 % (se 2.5; B's world without B, 97 families), -6 % (se 3.5; A) and +1.5 % (se 3.0; C).
- Strokes work as a brake, not as a lift. Bodies a little heavier than water sink 4 to 6 mm/s slower with strokes, light ones rise 3 to 8 mm/s slower, heavier ones go either way. In 2 of about 7,500 bodies strokes turned sinking into rising.

**What ended them?** Hunger, with hardly an exception, and few young; loss of the parts by mutation is 1 to 2 % per birth. B was overgrown: the light at its bodies fell from 0.65 to 0.48. The falls of A and C are ordinary family
fates: of 33 and 32 other families of 40 bodies or more, 27 % and 25 % did as badly at the same time. So no disadvantage of strokes is shown, and no advantage either.

**Why "away from food"?** By chance.
- Only B steers. With its turning weights cut the gain goes from -19.9 mm (se 2.3) to +2.5 mm (se 2.9); turned round it is +16.6 mm. In C the gain stays the same with the weights cut (-2.45 for -2.48 mm).
- Turning weights of new brains point either way (190 to 162 after 50 births, 207 to 191 after 200), and nothing in the world corrects them. The "0 of 8 directions" are eight looks at the same family, not eight observations.

**At sea a command to turn is often not obeyed.** The engine finds the steering sign of a body by a probe without weight, and the swim test has no weight either. With its real weight, a body with a hand-made "towards" brain goes
to the light in 29 % (A), 61 % (B) and 51 % (C) of 200 plans each; without weight in 85, 88 and 53 %. Bodies that sink slower than a third of their swimming speed obey (93 and 89 % in A and B), but in the median they sink 2 to 9 times
faster than they swim. In A and B the turns in the whole world agree with the test with weight, in C they do not. On the bed commands work: 75 to 81 % of the families turn as told.

**What would a perfect aim be worth?** (`wave_next worth`) Every grown free body was carried at 15 mm/s for 1,024 ticks, for free, in each of eight ways. Income against "not carried", standard error by cells:

| | up | down | to more light | to less light | to the best food patch | to the nearest body | a random way |
|---|---|---|---|---|---|---|---|
| 20261221 at 40,000, all 6,736 | +7.6 (0.7) | -5.1 (0.5) | +1.9 (0.5) | +3.1 (0.5) | +2.2 (0.5) | -0.9 (0.4) | +2.8 (0.5) |
| the same, mid-water with muscle, 857 | **+30.8** (2.6) | -17.4 (1.7) | +0.7 (1.4) | +2.5 (1.4) | +0.8 (1.3) | -3.2 (1.2) | +1.6 (1.4) |
| the same, on the bed with a gut, 1,759 | -0.2 (0.6) | -0.1 (0.6) | +4.6 (0.9) | +6.8 (1.1) | +6.5 (0.9) | 0.0 (0.6) | +6.7 (1.0) |
| 20261224 at 40,000 (group B's world), all 6,685 | +25.5 (1.0) | -23.6 (0.9) | +2.1 (0.5) | +1.9 (0.6) | +2.0 (0.5) | +2.5 (0.4) | +2.6 (0.5) |
| the same, mid-water with muscle, 2,223 | **+47.0** (2.4) | -31.7 (1.6) | +0.5 (1.1) | +3.3 (1.1) | +2.3 (1.2) | +1.4 (1.1) | +3.1 (1.1) |
| 20261128 at 200,000, all 4,637 | +12.4 (0.6) | -14.2 (0.6) | +2.1 (0.5) | +2.2 (0.5) | +0.9 (0.4) | +1.5 (0.4) | +2.4 (0.5) |
| the same, those that could bite, 115 | -0.5 (2.4) | -0.1 (2.0) | -2.1 (2.6) | +0.8 (3.0) | -0.4 (2.5) | -6.0 (3.2) | +1.3 (3.3) |

- **No sideways aim beats a random way**, not for plants, not for eaters on the bed, not for hunters. The mark, written before, was +10 % and more than a random way. At 60 mm/s it is the same (20261221: 3 to 13 % less than a random way).
- Up pays, and steering does not bring a body up: single bodies that turn towards the light above them climb -0.5 to +0.3 mm/s faster than without turning (median, five worlds, 200 plans each; the mark was 5 mm/s in a quarter of the plans, 1 to 17 % reach it).
- Why the best food patch is worth no more than any other: the eaters sit on a patch that is empty (0 to 3 % of its limit in 7 of 8 worlds), and nearly every other patch is fuller. Leaving pays a little, knowing where to go does not.

**Faults found in the engine** (not changed here)
1. *There are no lumps of food.* When a dead body reaches the bed, the 0.75 m patch under it takes at most 60 umol. The rest counts as buried at that moment and comes back spread evenly over the 9 m2 of the cell
   (`top_up_labile_in_place`, `distribute_patch_add` in `sim-life/src/lib.rs`). In three worlds 69 to 84 % of all dead matter was buried on arrival. In a real sea a dead body lies where it fell and is found by its smell.
   A book kept beside the engine (`wave_next lumps`) asks what a way to the nearest lump would earn if dead bodies stayed where they fell:

| income of the eaters on the bed, % (se) | way to the nearest lump against a random way: 5 mm/s | 15 mm/s | 40 mm/s | way to the lump against sitting: 5, 15, 40 mm/s |
|---|---|---|---|---|
| 20261221 at 40,000 (2,123 bodies) | +4.1 (0.6) | +7.8 (0.9) | +11.4 (1.3) | +2.7, +6.0, +9.7 |
| 20261221 at 80,000 (1,124) | +3.7 (0.3) | +7.7 (0.6) | +10.1 (0.7) | +1.9, +4.4, +6.6 |
| 20261224 at 40,000 (582) | +4.8 (0.6) | +10.9 (1.0) | +16.8 (1.4) | +1.5, +4.8, +10.3 |

   The mark (+10 % at 5 mm/s, a speed bodies have today) is missed in all three. (40 mm/s is what a clean chain of 5 to 8 parts swims; evolved bodies with muscle make 8 to 18 in the median.) But it is the only sideways aim found that beats a random way at all, and a random way loses 2 to 7 % against sitting, so lumps do not pay for
   moving as such. (A fourth world, 20261224 at 25,600, gave +4.2 and +8.6 %, but the book missed 30 % of the dead matter there and does not count.)
2. *A jump at muscle 0.02.* Above it a body moves by the jointed law, below it as one ball. The same bodies sink 36 or 103 mm/s (B's world), 49 or 137 (C's). By hand it is 55 to 78, between the two. For free bodies in mid-water,
   muscle that never moves was worth +14.8 of 24.6 umol, about 2.5 times what B's strokes gave. On the bed it does not matter.
3. *The steering sign is found without weight* (above).
4. *The senses look along a level frame.* The bodies tip (over 10 degrees in 43 to 64 % of the mid-water bodies with a flat plan), eye and smell do not. A true frame did not make the brains steer better (31, 49 and 44 %), so this is a small fault.
5. *Births at the limit of 8,192 bodies go by the number of the cell:* the 200 busiest of 2,562 cells get 78 to 99 % of the births of 512 ticks, where an even draw would give 59 to 63 %. That makes the fate of a small family a matter of its place.

**What was claimed on the way and did not hold.** That A and C fell because strokes are a disadvantage (measured against single bodies; against families it is an ordinary fate). That the steering sign is right in 130 of 150 plans (true
only without weight). That an aim has no worth because "towards" and "away" earned the same (both halves had gone to the same place; the table above is the proper test). That the wrong frame of the senses explains why commands fail
with weight. That a bed eater would gain 30 % from the best patch and a hunter 10 to 30 % from the nearest body (our own forecasts; measured +6.5 % and -6 %).

**What it means.** First strokes come by themselves, often enough. They pay only by keeping a body up in the light, which asks for no direction. In the present world no direction in the plane is worth anything, so nothing can select a
brain that steers, and a sign of the steering gain, plus or minus, is a coin toss of one family. A pass of gate 2A by such a toss would not be an animal that looks for food. No small change we tested on paper or beside the engine
gives a direction the +10 % that would show against the luck of families within a run at the speed bodies have today.

**Next: dead bodies stay where they fell** (new experiment, for one builder; behind a switch in a new profile, off everywhere else)
- *Honest expectation.* It will most likely not bring a steering swimmer by itself. Strokes like B's cost about 17 % of the income, and even a perfect aim at lumps earns only 2 to 10 % more than sitting. It is chosen because it repairs a
  plain fault, and because without it, or something like it, no direction is worth anything and every later step towards steering is a coin toss.
- *Physics and biology.* A carcass is a heap at one place. Patches of algae on real sea beds measure 10 to 100 cm2 (papers that cite Blanchard 1990 and Sandulli and Pinckney 1999, second hand), ours 5,600. The oldest
  trails of moving animals are grazing trails in the bed, by bodies of 2 to 7 mm that looked for organic matter (Evans and others 2020, doi 10.1073/pnas.2001045117; whose trails they are is disputed).
- *Smallest change.* A sinking parcel that reaches the bed, and a body that dies on it, stays in the list `aggregates` as a parcel at rest, rots at the rate of surface food (0.0009 per 8 ticks) and is eaten by the law of bed food, with its
  mass spread over a circle of 5 cm and the limit of the gut unchanged. No new sense: smell already smells parcels, left against right, over about 0.45 m. No new save format: parcels are saved today.
  Two traps: the present law for parcels gives nothing to a body that does not move against the parcel, so a lying parcel must NOT use it, otherwise it would pay for movement; and more than 6 parcels in a cell are melted
  together at their mean place, which must not happen to lying ones.
- *Why it does not reward swimming.* A body eats because it touches food, whether it swam, drifted or sat there when the food fell. 25 to 74 % of the sitters get some. A random way gets less than sitting.
- *Filter, 10 to 20 minutes for each world and speed.* `wave_next worth` in the changed engine with one more way, "to the nearest lying parcel", after 1,024 ticks with the switch on; the three worlds above.
  Predicted, eaters on the bed at 15 mm/s: +8 to +11 % against a random way (+4 to +5 % at 5 mm/s), and a random way worth no more than today (+7 % in 20261221 at 40,000).
  *Stop* if it is under +5 % at 15 mm/s in two of the three worlds, or if a random way earns more than today by 2 se: then the switch stays off and food on the bed is closed as a way to steering.
- *Only if the filter holds, selection.* The same three worlds, 8,192 ticks, four courses of chance each, switch on and off (24 runs). All eaters on the bed with muscle get nerve, full strokes and a smell weight towards or away, half and half.
  Predicted: descendants of "towards" over "away" 1.05 to 1.15 with lumps, 1.00 without. *Stop* below 1.03 or within 2 se of 1. No run from one cell before that; there we expect no pass of gate 2A (our guess: under 5 % per world).
- *Cost.* Building 5 to 7 hours (the water renewal of entry 8, somewhat larger, took 6 h 43 min from claim to commit), filter 1 to 2 hours, selection about 5 hours of one core.

**Second and third choice**
- *One law of falling for all bodies, and the steering sign found with weight.* It must be done before a world is certified: today muscle is paid for as a parachute, and commands fail in mid-water. But it gives no direction any worth
  (table above), and it takes away what makes muscle common now. Second, not first. Check for it: the same body at muscle 0.019 and 0.021 falls equally fast, at 55 to 78 mm/s for B's world; a "towards" brain with weight goes to the light in 80 % of the plans.
- *Finer food patches (brief 5.5).* A finer grid makes the sitter poorer but the mover hardly richer: at 5 mm/s it sweeps 3 umol in 1,024 ticks, 4 % of an income. As an upper limit the eaters of 20261221 were
  carried at 60 mm/s over today's patches, which crosses edges as often as 15 mm/s over patches four times finer and sweeps more food: a random way earned +38.0 % (se 2.5), the best patch +35.0 % (se 2.3). So a finer grid would pay
  for moving, in any direction, and not for steering.
- Also weighed: hunters (no gain from the nearest body, which is 0.1 m away; what they eat is mostly their own young, brief 5.4); fair birth order and several runs for each arm (less noise, but no reason to steer; needed for every later run from one cell).

**Limits.** Three worlds at the fast mutation rate; the payment of B is one family. The aims were tested for 32 s of life, in three worlds, on bodies carried by hand; the 32 swimmers of B's world alone are too few to see anything below 20 %. The book of the lumps does not take the lumps out of the even rain
and does not let its bodies die. The steering tests with weight are single bodies in still water; the whole world agrees with them in A and B only.

## Running since 2026-12-25, do not repeat
Being built on the cloud machine since 2026-12-26 16:00 UTC (branches `wk9/*`, pushed when they are examined): repairs of the faults of entry 10, each behind its own switch, all off by default. Dead bodies stay where they
fell; births at the limit of 8,192 bodies in a fair order; one law of falling for all bodies; the steering sign found with the real weight. Designs, marks and predictions come as entry 11, before any run.

Free for another computer: brief 5.2 with seed 20261222 (both rates, to tick 80,000).
