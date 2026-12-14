# Results in detail

All errors are the mean absolute angle error over whole recordings, in degrees, averaged over random
seeds. `python scripts/reproduce_results.py` recomputes them and writes [`results.json`](results.json).

![Held-out error, baseline and ActuBench](../assets/heldout_error.png)

## RS03: one load held out at a time

| Load held out | Baseline | ActuBench |
|---|---|---|
| 0 kg | 0.46° | 0.32° |
| 0.247 kg | 0.32° | 0.24° |
| 0.474 kg | 2.96° | 0.28° |
| 0.927 kg | 2.23° | 0.75° |
| 2.29 kg | 2.92° | 1.51° |
| **Mean** | **1.78°** | **0.62°** |

The heaviest load is the hardest, because the model has to extrapolate beyond everything it was fitted on.

## What each ingredient adds

| RS03, mean of the five loads | Error |
|---|---|
| Baseline: sliding + viscous friction | 1.78° |
| + breakaway friction | 1.11° |
| + friction that grows with load | 0.70° |
| + holding each command | **0.62°** |

| RS06, 200 mm arm held out | Error |
|---|---|
| Baseline: sliding + viscous friction | 1.43° |
| + separate encoder zero and torque scale per session | 1.37° |
| + breakaway and load friction | 1.41° |
| + torque scale fitted, early arm's length freed | 1.16° |
| + holding each command, separate friction with torque off | **0.79°** |

The order matters: each row is added to the ones above it. On RS06, breakaway and load friction alone did
not help. The gain came from the torque scale and from how the motor behaves with torque off.

## Driven motion and free swings

| Test | Baseline, driven | ActuBench, driven | Baseline, drops | ActuBench, drops |
|---|---|---|---|---|
| RS03, kp 25 | 0.24° | 0.24° | 1.45° | 0.70° |
| RS06, 200 mm arm | 0.56° | 0.34° | 3.06° | 1.64° |
| RS06, 0.927 kg at 200 mm | 0.53° | 0.32° | 2.45° | 2.19° |

On RS03 almost all of the gain is in the drops. Averaged over the five held-out loads, driven error only goes
from 0.45° to 0.39°, while drops go from 5.09° to 1.18°. RS06 improves in both.

Driven motion is the easier case because the controller keeps pulling the arm back on track. Drops are
where a friction model shows its weaknesses, and where most of the remaining error is.

## Compared with BAM's own models

BAM's six models were also fitted to the same RS03 recordings, apart from the kp 25 ones. The best of them, m6,
scored 0.53° on those kp 25 recordings, against 0.54° for the baseline here and 0.36° for ActuBench. Those fits used
BAM's multi-worker mode, so see the optimizer note in [methodology](methodology.md#differences-from-bam).

## Where the models still fail

- **Drops at the balance point.** In nine drops, gravity at release was almost exactly equal to breakaway
  friction. Some of those arms fell and some stuck, with no visible difference beforehand. The models
  predict them no better than a coin toss, so they are excluded from fitting and scoring. They are listed under `bifurcation` in
  [`configs/`](../configs).
- **RS03 driven under heavy load.** With both models fitted to everything, ActuBench tracks driven motion
  better at light loads but worse at the two heaviest: 0.37° against 0.29° at 0.927 kg, and 0.78° against 0.66°
  at 2.29 kg. It gives up accuracy there to get the drops right.
- **The RS03 torque scale isn't pinned down by motion.** Values from 1.15 to 1.23 fit about equally well. The model
  uses 1.17, from the slow sweeps.
- **RS06 was recorded on two dates that don't quite agree.** The slow sweeps gave torque scales about 8% apart. It could be a
  different motor unit or an early arm that was shorter than its drawing, and the data can't tell which.
  The model absorbs the difference in a length factor for that arm, which is not a real measurement.
