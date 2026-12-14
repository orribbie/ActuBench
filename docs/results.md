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

## EL05: one load held out at a time

| Load held out | Baseline | ActuBench |
|---|---|---|
| 0 kg | 0.25° | 0.22° |
| 0.13 kg | 1.09° | 0.67° |
| 0.244 kg | 0.79° | 0.68° |
| 0.584 kg | 1.17° | 1.81° |
| **Mean** | **0.82°** | **0.85°** |

ActuBench is better at the three lighter loads and clearly worse at the heaviest. The loss is all in the
drops: the model gets the swing right but stops the arm about 10° from where it really came to rest. Driven
motion at that load is slightly better (0.48° to 0.45°). Once that load is included in the fit, as it is in the released
model, the in-sample error is 0.42°.

EL05 needed a different friction model from the other two motors:

| EL05, mean of the four loads | Error |
|---|---|
| Baseline: sliding + viscous friction | 0.82° |
| + breakaway friction | 1.87° |
| + breakaway and load friction (what worked on RS03) | 1.53° |
| + load friction only (released) | 0.85° |

With the breakaway term, the fit predicted that a released 0.244 kg arm would stop at about 29° when it
really came to rest within 3° of the bottom. EL05 does have breakaway friction, since free-shaft tests measured 0.17 N·m. These
recordings just don't pin it down well enough to fit. The released model therefore lets small loads fall
too easily.

## What each ingredient adds on RS03 and RS06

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
| EL05, kp 25 | 0.21° | 0.20° | 1.65° | 1.13° |

On RS03 almost all of the gain is in the drops. Averaged over the five held-out loads, driven error only goes
from 0.45° to 0.39°, while drops go from 5.09° to 1.18°. RS06 improves in both.

Driven motion is the easier case because the controller keeps pulling the arm back on track. Drops are
where a friction model shows its weaknesses, and where most of the remaining error is.

## Compared with BAM's own models

BAM's six models were also fitted to the same RS03 recordings, apart from the kp 25 ones. The best of them, m6,
scored 0.53° on those kp 25 recordings, against 0.54° for the baseline here and 0.36° for ActuBench. Those fits used
BAM's multi-worker mode, so see the optimizer note in [methodology](methodology.md#differences-from-bam).

## Where the models still fail

- **Drops at the balance point.** In ten drops, gravity at release was almost exactly equal to breakaway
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
- **EL05 under its heaviest load**, as described above. It was also recorded with only one arm (75 mm), one damping
  gain (kd 0.3) and nothing above kp 40, so treat it as a starting point at robot gains.
