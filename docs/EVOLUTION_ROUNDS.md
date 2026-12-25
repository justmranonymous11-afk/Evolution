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

## Running since 2026-12-25, do not repeat
On the cloud machine, engine of commit 0b4205f, `v21-r2`, mutation rate 0.2, one thread each:
- brief 5.1, second arm, from the same world as entry 1, to tick 208,192;
- brief 5.2, seed 20261221 from one cell, to tick 40,000 first, then to 80,000.

Free for another computer: brief 5.2 with seed 20261224, and all of 5.3.
