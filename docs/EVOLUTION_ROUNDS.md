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
  world does the same between ticks 90,112 and 106,496 (611,821 to 255,635). The cause is being looked for; it comes before any longer run.
- **Limits.** One seed, one run in each arm. Seed 20261224 is still to be done.

## Running since 2026-12-25, do not repeat
On the cloud machine: the cause of the halved living mass of entry 3 (replay of seed 20261221 at the normal rate from tick 80,000).

Free for another computer: brief 5.2 with seed 20261224 (both rates, to tick 80,000), and all of 5.3.
