# What halves the living mass (seed 20261221, profile v21-r2)

> Kept as written, for its tables. **Corrected by the part "Second reader" at the end:** the heat is the season of the model, not a start-up drift, and it is
> hottest at the north pole, not in the tropics. Both causes work together in the fast world. The short version is entry 4 of `docs/EVOLUTION_ROUNDS.md`.
> `crash` is the program `budget` in this folder, `look` is `look`, `second/climate.py` is `an_climate.py`. The other small scripts and the tables they name
> were not kept.
> Point 5.3 of the second reader ('floating is almost free') is answered by entry 5 of `docs/EVOLUTION_ROUNDS.md`: it looked at one line of the upkeep only.

Marks: MEASURED (file or command), READ IN CODE (file:line in `wt/integ`), GUESS.
All paths are below ``. My files are in `evo_r1/crash/`, results in `evo_r1/crash/out/`.
Slow = mutation rate 0.05 (`long/w1_seed21`, `evo_r1/e52_s21_ctl`). Fast = mutation rate 0.2 (`evo_r1/e52_s21`). C = carbon in umol. kt = 1000 ticks.
World names: s080 s090 s098 s102 s106 s120 = slow world at that tick / 1000. f040 f077 = fast world. All windows are 512 ticks.

## Answer

1. About 45 % of the carbon before the fall sat in about 2,500 heavy bodies that were waiting for a birth slot. The body cap (8,192) refused them. This store exists only while the light income is clearly above the upkeep of a full cap.
2. When that surplus goes, the store is used up and never refilled. The mass halves although gross fixation falls by only a few percent. It is a threshold, not a mass death.
3. The surplus is lost for a different main reason in each arm:
   - **Slow arm: heat.** The climate step runs once per 16,384 ticks and warms the tropical seas by about 2 K each time, far beyond the best temperature for photosynthesis (291 K). With the old temperatures the fall does not happen.
   - **Fast arm: a change of habitat.** Bodies lighter than sea water spread from 384 to 4,828, take the light above the bed and shade it. Without them the mass returns. The old temperatures alone do not bring it back.
4. The heat steps push both arms. My first idea (floating bodies cause both falls) is wrong for the slow arm; three runs below refute it.

## 1. The test that decides: two edits in both arms

`climate=` holds the cell temperatures of an earlier saved world of the same seed. "Light bodies ended" ends every body and spore whose genome is lighter than the border and repeats it every 256 ticks (they die of old age through the normal engine path, their carbon goes to detritus). MEASURED, `out/<run>.ser.tsv`.

| run | start | edit | live C at start | live C at end | untouched world at that time |
|---|---|---|---|---|---|
| `p090_clim` | slow 90,112, before the fall | temperatures of tick 80,000 | 611,821 | **608,910** at 103,424 (lowest 531,393) | 270,696 |
| `p090_nofloat` | slow 90,112 | bodies < 1025 kg/m3 ended | 611,821 | 309,889 at 104,192, still falling | 262,720 (104,448) |
| `x_clim` | slow 106,496, after the fall | temperatures of tick 80,000 | 255,635 | **457,633** at 111,104, still rising | about 249,000 (110,592) |
| `x_dense` | slow 106,496 | bodies < 1065 kg/m3 ended (3,635 bodies, 119,201 C) | 255,635 | 267,526 at 110,848 | about 249,000 |
| `x_climf` | fast 80,000, after the fall | temperatures of tick 40,000 | 247,763 | 293,918 at 82,624, flat since 80,768 | about 223,000 (82,944) |
| `x_nofloat` | fast 77,824 | bodies < 1025 ended (4,823 bodies, 168,401 C) | 247,678, then 179,405 | **447,000** at 81,920, still rising | 251,857 |
| `x_rand` | fast 80,000 | same number of bodies and spores ended at random (4,833 bodies, 169,504 C) | 247,763, then 148,909 | 254,204 at 81,856, flat | 251,857 |

- Slow arm: temperature decides, light bodies do not. Fast arm: the other way round.
- `x_rand` is the twin of `x_nofloat`. Thinning alone gives nothing: floaters are back at 4,885 and the mass at 254,204 after 1,856 ticks.
- `x_nofloat` was stopped by me at 82,688, `p090_nofloat` at 104,192. Both had shown their result. The start points of `x_nofloat` and `x_rand` differ by 2,176 ticks, because the saved world of 77,824 was removed while I worked. Both lie on the same plateau.
- `x_climf` ran 3,072 ticks, `x_clim` 4,608. After 1,280 ticks `x_clim` was at 324,545 and climbing; `x_climf` was at 289,696 and flat.
- The tool does not change the world. Live C and population of the untouched windows equal the recorded series exactly: 623,858 at 90,624; 454,458 at 98,816; 283,896 at 102,912; 255,630 at 107,008.

## 2. Carbon budget

MEASURED, `python3 cap.py ...` = `out/T_cap.txt`. Thousands of umol per kt. "Can feed" = (light + detritus - virus) / (respiration per body), as a share of the cap of 8,192.

| world | light | detritus | respired | virus | NET | in dead bodies | can feed | bodies | live C | C per body |
|---|---|---|---|---|---|---|---|---|---|---|
| s080 | 650 | 133 | 572 | 76 | 135 | 102 | 1.24 | 8,192 | 597,481 | 72.9 |
| s090 | 623 | 118 | 591 | 75 | 76 | 58 | 1.13 | 8,192 | 617,839 | 75.4 |
| s098 | 605 | 133 | 611 | 82 | 45 | 76 | 1.07 | 8,192 | 461,339 | 56.3 |
| s102 | 632 | 136 | 611 | 99 | 58 | 101 | 1.09 | 8,192 | 294,192 | 35.9 |
| s106 | 646 | 96 | 577 | 90 | 75 | 77 | 1.07 | 7,750 | 255,632 | 33.0 |
| s120 | 571 | 55 | 494 | 60 | 72 | 74 | 0.96 | 6,853 | 223,447 | 32.6 |
| f040 | 699 | 63 | 588 | 25 | 149 | 143 | 1.25 | 8,192 | 641,741 | 78.3 |
| f077 | 667 | 23 | 579 | 62 | 49 | 65 | 0.96 | 7,224 | 246,982 | 34.2 |

- "NET" is about one fifth of gross at best. That is why gross looks healthy while the mass halves.
- During the fall NET (45 to 58) is below the carbon in dead bodies (76 to 101).

### The waiting line

READ IN CODE: a body may divide above `48 + 2*(nodes-1)` umol (`sim-life/src/lib.rs:49963-49979`). Births are granted only into free places, `FREE_CAP - live` (`:50200`); refused bodies go on growing (`:50482`).

| | s080 | s090 | s098 | s106 | s120 | f040 | f077 |
|---|---|---|---|---|---|---|---|
| C above the division threshold | 267,169 | 282,732 | 145,781 | 0 | 0 | 297,024 | 0 |
| bodies above it | 2,545 | 2,586 | 1,896 | 0 | 0 | 2,586 | 0 |
| 99 % quantile of C per body | 468 | 510 | | 66 | 66 | 524 | 70 |
| mean birth mass | 42.6 | | 47.2 | 24.1 | 24.1 | 48.8 | 24.0 |

MEASURED (`out/*.bodies.tsv`, `an.py`). The store explains 283k of the 357k lost between s090 and s106. The number of bodies falls last, and little. Built nodes do not shrink (6.7 to 7.0 slow, 6.4 to 8.1 fast). Bodies become lighter, not smaller. Smaller newborns and fewer two-parent births (95 % to 30 %, 91 % to 5 %) follow from the vanished line.

### Deaths

Per kt, starved / turned to spore / old age (MEASURED, `an.py`): s080 2340/938/576, s098 3645/350/453, s106 4955/201/270, s120 4760/461/377, f040 461/4029/715, f077 1959/893/496. Starved bodies carry about 13 C, so starvation does not empty the store. The big bodies leave by old age and by division. Mean age of the living: 4,830 to 2,913 (slow), 3,856 to 4,349 (fast): opposite directions. Births: 2.9k to 5.2k per kt (slow), 4.0k to 2.4k (fast): opposite directions.

## 3. Heat

READ IN CODE: `sim-geo/src/lib.rs:1282` runs `climate` when `t % DAY == 0`, `DAY = 16,384` (`protocol/src/lib.rs:6`). Each call makes 4 small relaxation steps (`:923-934`) from the start profile `296 - 34*l*l` (`:229-232`). Light use is `exp(-((T-291)/23)^2)` (`sim-life/src/lib.rs:28644`). Maintenance has no temperature term (`compute_non_quiescent_maint`, `:3407`).

MEASURED, `python3 heat.py` = `out/T_heat.txt` (1,516 wet cells):

| climate step at tick | hottest sea | wet cells above 306 K | sum of light-use factor | light of the s080 bed bodies, only T changed |
|---|---|---|---|---|
| 32,768 | 305.9 K | 0 | 1,061 | 1.14 |
| 65,536 | 310.0 K | 495 | 935 | 1.00 |
| 81,920 | 312.0 K | 643 | 804 | 0.94 |
| 98,304 | 313.9 K | 629 | 705 | 0.90 |
| 114,688 | 315.9 K | 629 | 637 | 0.86 |
| 147,456 | 316.0 K | 629 | 624 | 0.87 |

- The global mean falls (288.4 at 40,000 to 279.7 K at 160,000) while the tropics heat up and the poles freeze. The mean hides the heat.
- The tropics settle at about 115,000 ticks. So this is the start-up drift of the climate model. GUESS: not an intended event.
- Loss of 10 to 14 % of light is about the whole surplus (1.24 to 1.07 in section 2).
- Stock at the start and end of each geology day, slow: 683,377 to 468,221 (day from 81,920), 468,221 to 241,508 (from 98,304). Fast: 789,803 to 512,446 (from 49,152), 512,446 to 247,763 (from 65,536). The extended fast world lost another 900 bodies within 1,024 ticks after 81,920 (7,384 to 6,487).
- The slow fall starts about 10,000 ticks after the step at 81,920. GUESS: the heavy bodies live on until old age (at most about 7,112 ticks) and are then not replaced. Old-age deaths above 100 C rise from 119-160 per kt (90,112) to 330 (93,696) in `p090_nofloat`. The held-climate world shows the same wave (down to 531,393 near 94,700) but recovers.

## 4. Habitat and shade

MEASURED, `python3 cls.py ...` = `out/T_class.txt`. Light income in thousands per kt (bodies in brackets).

| class by density | s080 | s090 | s098 | s102 | s106 | s120 | f040 | f077 |
|---|---|---|---|---|---|---|---|---|
| floats, < 1025 | 4 (36) | 21 (110) | 45 (379) | 56 (514) | 92 (770) | 208 (1,721) | 44 (384) | **453 (4,828)** |
| 1025-1065 | 90 (1,149) | 87 (930) | 109 (1,980) | 129 (2,513) | 148 (2,911) | 125 (3,057) | 87 (1,013) | 59 (853) |
| dense, > 1065 | 496 (7,007) | 459 (7,152) | 382 (5,833) | 303 (5,165) | 267 (4,109) | 144 (2,058) | 487 (6,795) | 112 (1,576) |

Shade is real in both arms. MEASURED, `python3 shade.py ...` = `out/T_shade.txt`. Light per bed body and kt, by cross-section floating above it in the cell; a body needs about 65 to 75:

| above the bed | s080 | s090 | s102 | s106 | s120 | f040 | f077 |
|---|---|---|---|---|---|---|---|
| nothing | 81.8 | 82.5 | 69.9 | 76.5 | 81.9 | 88.2 | 79.0 |
| < 10 | 36.3 | 43.6 | 36.3 | 34.5 | 41.2 | 53.3 | 37.0 |
| 10-30 | 14.7 | 7.6 | 14.1 | 19.3 | 18.2 | 20.9 | 16.3 |
| >= 30 | 4.8 | 0.9 | 1.7 | 3.8 | 2.7 | 2.3 | 3.3 |
| bed bodies with nothing above | 5,315 | 4,726 | 2,705 | 2,408 | 1,538 | 3,855 | 1,380 |

- In the slow arm the shade above the bed is mostly a result, not a cause: many bodies in the water are young and still sinking (mean age about 500 ticks), and births doubled. Ending all light bodies did not help (`x_dense`).
- In the fast arm the bodies above are true floaters. They fix light but eat almost no detritus (63 to 23 thousand per kt).
- It is not one clone. f077: 3,131 different genomes, the commonest has 32 bodies. Many families became light.

## 5. Explanations tested

| explanation | what decides | result |
|---|---|---|
| lineage with another life history | same change in both arms, one family large | refuted as common cause: births and age go in opposite directions; largest family 3 % of bodies (`fam.py`, slow, `p090_nofloat`) |
| a stock runs out | NP, CO2, H2S, O2, spore bank | refuted: ocean NP 9.998e9, CO2 4.4e11, H2S 1.0e9 throughout; NP per occupied cell never below 3.4e4, CO2 never below 1.5e6. O2 halves in the slow ocean but fermentation stays tiny. Spore bank was full 20,000 ticks earlier |
| virus | net loss before and after | refuted as cause: slow 76 to 60, fast 25 to 62; in all recovering worlds the loss rose (to about 90-110) and the mass still rose. It is a constant tax of about 10 % |
| light, dust, sea level | par, turbidity, sea level | par 1, dust 0, sulfate 0, sea level 0 throughout |
| heat | hold the temperature | **main cause slow arm**, push in the fast arm |
| change of habitat | end the light bodies | **main cause fast arm**, not the slow arm |

## 6. What it means for swimming and hunting

MEASURED, `hunt.py`, `out/*.ser.tsv`, `PredSweepDiag` in `out/*.txt`.

| world | could bite | their NET per kt | largest prey (99 %) | C per cell around them |
|---|---|---|---|---|
| f040 | 52 | +22.0 | 524 | 1,109 |
| f077 | 10 | +0.8 | 70 | 419 |
| s080 | 131 | +24.3 | 468 | 1,711 |
| s090 | 146 | -16.7 | 510 | 1,692 |
| s098 | 37 | -4.9 | | 885 |
| s106 | 10 | -1.4 | 66 | 417 |
| s120 | 11 | +11.7 | 66 | 429 |

- They are bed dwellers that live on light, with little meat income. They lose their own light first (NET -16.7 at 90,112, while prey was still at its richest). Then they lose heavy prey and neighbours.
- With the floaters ended, the fast world got them back: 10 to 125 that could bite, strokers up to 124, but only 3 more meals in 4,800 ticks.
- Holding the climate kept the mass but not the hunters: 119 to 35-66 in `p090_clim`, 23,015 touches counted by the sweep, no kill. So a high stock is not enough for hunting.
- The "large prey" of a healthy world are mainly bodies refused by the cap. Large prey is a by-product of the cap.

## 7. One cheap experiment that could prove me wrong

Fast arm, before the fall: `evo_r1/keep/e52_s21_40000.gnsz`, 32,704 ticks. Command, from `evo_r1/`: `RAYON_NUM_THREADS=1 ../tgt_evo/release/crash flow keep/e52_s21_40000.gnsz crash/out/p040_nofloat 32704 nofloat purge` (only light genomes are ended, the climate goes on normally).
- I expect more than 400,000 C at 72,704, where the untouched world has 253,703.
- If it still falls below 300,000, floating bodies are not the main cause in the fast arm. Then heat, or something I have not seen, is, and my split between the arms is wrong.
- This is the missing half: I showed prevention in the slow arm, but only a cure in the fast arm.

## 8. Limits

- One seed. Two mutation rates.
- Holding the temperature changes only the cell temperature that life sees, not ice, rain or air.
- Why light bodies win in the fast arm and stay few until 106,000 in the slow arm: GUESS, more mutations find the lipid route sooner. Not tested. Heat may also help them.
- In the slow arm floaters go on spreading (1,721 at 120,000, 2,761 at 160,000). They may matter there later. Not tested.

---

## Second reader

Same marks. My files: `evo_r1/crash/second/` (`tool/` = own program `look`, `climate.py` = own copy of the climate step, `look_*.txt`, `a1_*`, `a2_*`, `bud.py`). My own numbers come from the saved worlds and the recorded series, not from the tables above.

**Verdict: partly right.** The store behind the body cap is real. Temperature is real. Floaters matter in the fast arm; my own test, made to refute that, supports it. Wrong is what the heat is, where it is, and that it settles. So the proposed remedy (a settled climate at the start) would not work.

### 1. Numbers I checked by my own route

| claim | my result | mark |
|---|---|---|
| 45 % of live C waits behind the cap | carbon above the birth mass: 45.5 % (slow 80,000), 46.0 % (90,112), 31.0 % (98,304), 0.0 % (106,496); fast 46.9 % (40,000), 0.0 % (80,000); third world, seed 20261224, 36.5 % (40,000), 0.0 % (80,000) | MEASURED `look_*.txt`. Confirmed |
| the cap refuses births until the fall ends | refused births reach 0 when the mass reaches its floor: fast 69,632, slow about 104,000, seed 20261224 57,344 | MEASURED `cap_denied_births`, series.jsonl. Confirmed in 3 of 3 worlds |
| temperature alone costs 10 to 14 % of light | same bodies, same places, other temperature. Slow 80,000: -6.0 % (temperatures of 90,112), -10.7 % (98,304), -15.4 % (120,000). **Fast 40,000: -14.1 % (80,000)** | MEASURED. Confirmed, and as large in the fast arm |
| nothing leaks | live C change minus all flows = 0 umol in both of my runs over 9,216 ticks | MEASURED `a1/a2 .txt` |

### 2. What is wrong: it is the season, not a start-up drift, and not the tropics

- READ IN CODE: the climate step uses the sun of the season, `Orbit::at(t % YEAR)` (`sim-geo/src/lib.rs:904-905`), with `YEAR = 32 * DAY` = 524,288 ticks (`protocol/src/lib.rs:7`, `docs/MASTER_SPEC.md:53`). A run of 200,000 ticks is the first 38 % of one year: northern spring, summer, start of autumn.
- MEASURED: the hottest water moves from the equator (305.9 K at sine of latitude +0.08, tick 40,000) to the north polar cap (315.9 K at +0.92, tick 120,000) and is back at 306 K at +0.58 at tick 200,000. The equator cools after 80,000 (band +0.08: 307.1, 306.2, 304.9, 303.4 K). The southern bands freeze all the time (band -0.42: 283.8 to 264.9 K).
- MEASURED: my copy of the climate step, started from the start profile, gives the 12 band temperatures of seven saved worlds within about 2 K.
- MEASURED, light fixed just before and just after each climate step:

| step at | 32,768 | 49,152 | 65,536 | 81,920 | 98,304 | 114,688 | 131,072 | 147,456 | 163,840 | 180,224 | 196,608 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fast, seed 21 | -8.3 % | -8.9 | -7.2 | -9.3 | -6.9 | | | | | | |
| slow, seed 21 | -6.8 % | -7.2 | -5.9 | -7.3 | -5.8 | -6.2 | -2.7 | **+1.6** | **+4.6** | **+6.5** | **+8.6** |
| seed 20261224 | | -5.4 % | -8.3 | -10.7 | -7.4 | -6.1 | -2.6 | **+2.2** | **+4.8** | **+7.1** | |

- The sign turns after midsummer (tick 131,072) in both worlds that got that far. A drift that settles at 115,000 cannot do that. The slow world went from 6,005 bodies (163,840) to 7,229 (200,000).
- The light-use factor in my copy swings between 0.41 and 0.66 for ever. There is no settled state to start from.
- READ IN CODE: the best temperature (291 K, width 23 K) is one constant for all life (`sim-life/src/lib.rs:28643-28644`, `:46655-46656`). No gene changes it. Life can only move, not adapt.
- PREDICTION that can prove me wrong: the slow world continued from 200,000 should be back at the cap of 8,192 at about 215,000 to 245,000 and refill part of the store.

### 3. The split between the arms: my test

Matched runs from `keep/e52_s21_40000.gnsz` (fast arm, before the fall, 385 floaters), 9,216 ticks each. "Hot" = the temperatures of tick 80,000 put in at once. MEASURED, `second/a1_f040_hot.ser.tsv`, `second/a2_f040_hot_nofloat.ser.tsv`.

| at 49,152 to 49,216 | untouched | hot | hot, floaters ended |
|---|---|---|---|
| live C | 789,803 | **444,600**, falling | **607,194**, flat to rising |
| live C, mean of the run | 756,679 | 531,564 | 572,716 |
| store | not recorded | 119,789 | 257,810 |
| can feed | 1.25 at 40,000 | 1.08 to 1.11 | 1.09 to 1.14 |
| floaters | not recorded | 2,112 | 13 |
| could bite, mean | 87 | 36 | 97 |
| strokes, mean | 37 | 20 | 56 |
| kills in the run | 9 | 6 | 22 |

- Heat alone, with few floaters at first, takes the surplus from 1.25 to 1.08 at once and 44 % of the mass in 9,000 ticks. So "restoring old temperatures barely does" must not be read as "heat is a side issue" in the fast arm.
- Heat without floaters does not empty the store. So floaters are needed for the full fall there. This is the prevention half that was missing, with the heat given in one step instead of two.
- Both together make the fall in the fast arm. Neither is the main cause alone. The purge after the first one ended only about 180 bodies (7.6k C), so it is not a food pulse.
- Weak points: one pair, and the mass of a world at the cap swings by 100,000 or more in 2,000 ticks by itself. The difference at the end (163k) is large, the difference of the means (41k) is not.
- Budget of the fast arm, from the table in section 2: total light income falls only 5 % although temperature alone would take 14 %. So the new community catches MORE light than the old one would. What it loses is detritus (-40k), virus (+37k) and a dearer body (71.8 to 80.2 per body; 6.4 to 8.25 nodes).
- Left out above: `x_nofloat` turned down at the next climate step: 447,004 at 81,920, then 442,453, 436,217, 429,594 at 82,688, light -9 %. The cure without floaters does not outlast the season for sure.

### 4. Ecology or defect?

- Not a leak and not a wrong account. The carbon budget closes to 0.
- **The height before the fall is a cap effect.** 267,000 to 297,000 umol were bodies that could not divide because the count was full. Without that store the slow world goes from about 319,000 (80,000) to 256,000 (106,496) to 223,000 (120,000): a loss of 20 to 30 %, not of 60 %.
- **The trigger is the season**, intended by the spec, but with one year = 524,288 ticks and no heritable temperature optimum it acts on life as a slow outside tax.
- **Ordinary ecology** is the third part: floaters win in the fast arm.

### 5. What I would do

1. Do not repair the mass. Report "bodies it can feed / 8,192" and light income instead of live carbon.
2. Do not add a "settled climate". Choose between: (a) a heritable temperature optimum with an honest cost, (b) yearly mean sun for the climate of evolution runs, as a new profile. My copy gives a steady light-use factor of 0.71 for (b), against 0.43 to 0.60 now. Both change the physics, so the owner decides. Compare runs only at the same tick.
3. For hunting the floaters matter more than the mass. READ IN CODE: a body made of fat pays at most 500 uJ more than the basic 54,000 (`sim-life/src/lib.rs:22879`, `:901`), so floating is almost free. Check that cost against real cells (fat costs more to build). Correct it only if physics says so, not because it helps swimmers.
4. Held climate kept the mass but not the hunters (`p090_clim`). So hunting still has to pay by itself. That stays the first problem.

### 6. Floaters removed from the normal world at tick 200,000 (2026-12-25)

Seed 20261221, rate 0.05, 32,768 ticks, `crash flow` with `nofloat purge` (3,439 bodies and 3,543 spores at once, then 3,552 more bodies over 128 purges) and
with `randkill` (3,439 bodies and 3,543 spores at random, once). Every 256 ticks one sample. `store` is the carbon above what a body needs to divide.

| tick | no floaters: live | store | light fixed / 256 | random: live | floaters | light fixed / 256 |
|---|---|---|---|---|---|---|
| 200,256 | 180,116 | 0 | 156,343 | 181,607 | 2,534 | 152,391 |
| 204,096 | 276,939 | 7,235 | 181,925 | 223,556 | 4,210 | 162,026 |
| 208,192 | 380,909 | 76,953 | 186,853 | 221,107 | 4,166 | 160,414 |
| 212,288 | 457,127 | 137,235 | 186,693 | 220,485 | 4,164 | 160,804 |
| 216,384 | 664,112 | 321,855 | 193,525 | 239,541 | 4,644 | 176,681 |
| 220,480 | 876,717 | 529,145 | 193,742 | 233,872 | 4,871 | 173,845 |
| 224,576 | 863,885 | 526,969 | 184,474 | 233,208 | 4,803 | 173,603 |
| 228,672 | 885,959 | 541,469 | 193,529 | 232,150 | 4,858 | 173,956 |
| 232,768 | 1,052,585 | 701,455 | 197,161 | 242,869 | 5,157 | 184,213 |

The world without floaters was still storing carbon at the end, so its last value is not a level.
