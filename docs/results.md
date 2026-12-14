# Results in detail

Every error here is the mean absolute angle error over whole 6-second recordings that were left out of the fit.
**Plain** means sliding plus viscous friction with one torque scale, fitted to the same recordings with the same
optimizer. `python scripts/reproduce_results.py` recomputes everything and writes [`results.json`](results.json).

![Error on recordings left out, driving and drops](../assets/heldout_error.png)

Driving and drops are kept apart because they answer different questions. While the motor drives, the controller keeps
pulling the arm back, so errors stay small. After a release nothing corrects them, and one wrong call about where the
arm stops costs tens of degrees. A plain average would be decided by a few drops.

Overall, counting both equally, the error compared with plain friction is **52% lower for RS03, 10% lower for
RS06 and 6% lower for EL05** with each load left out in turn.

## RS03

| Left out | Driving: plain | Driving: ActuBench | Drops: plain | Drops: ActuBench |
|---|---|---|---|---|
| 0 kg | 0.42° | 0.33° | 0.59° | 0.30° |
| 0.247 kg | 0.30° | 0.23° | 0.36° | 0.26° |
| 0.474 kg | 0.34° | 0.25° | 9.69° | 0.36° |
| 0.927 kg | 0.40° | 0.39° | 6.67° | 1.59° |
| 2.29 kg | 0.77° | 0.76° | 8.13° | 3.35° |
| all recordings at kp 25 | 0.24° | 0.24° | 1.45° | 0.70° |

Almost all of the gain is in the drops. Breakaway friction decides whether a released arm falls at all, and plain friction
gets that wrong. With 0.927 and 2.29 kg, driven motion is no better than with plain friction.

## RS06

| Left out | Driving: plain | Driving: ActuBench | Drops: plain | Drops: ActuBench |
|---|---|---|---|---|
| 0 kg at 100 mm | 0.61° | 0.63° | 0.97° | 0.83° |
| 0.247 kg at 100 mm | 0.50° | 0.52° | – | – |
| 0.474 kg at 100 mm | 0.46° | 0.45° | 3.46° | 4.19° |
| 0.927 kg at 100 mm | 0.55° | 0.48° | 7.26° | 10.13° |
| 2.29 kg at 100 mm | 0.65° | 0.54° | 3.11° | 3.31° |
| 0.927 kg at 200 mm | 0.53° | 0.32° | 2.45° | 2.19° |
| 1.143 kg at 200 mm | 0.57° | 0.38° | 2.08° | 1.96° |
| 2.29 kg at 200 mm | 0.77° | 0.35° | 0.94° | 0.87° |
| the whole 200 mm arm | 0.56° | 0.34° | 3.06° | 1.64° |

Driven motion on the 200 mm arm improves by a third or more. On the 100 mm arm, where the torques are lower, the gain is small or
none. Drops are better on the long arm and worse with 0.474 kg and up on the short one.

## EL05

| Left out | Driving: plain | Driving: ActuBench | Drops: plain | Drops: ActuBench |
|---|---|---|---|---|
| 0 kg | 0.26° | 0.23° | 0.20° | 0.21° |
| 0.13 kg | 0.30° | 0.24° | 3.47° | 2.24° |
| 0.244 kg | 0.30° | 0.26° | 2.25° | 1.94° |
| 0.584 kg | 0.48° | 0.45° | 3.23° | 5.89° |
| all recordings at kp 25 | 0.21° | 0.20° | 1.65° | 1.13° |

Driven motion is slightly better at every load. Drops are better at middle loads and clearly worse at the heaviest, where the
model gets the swing right but stops the arm about 10° from where it really came to rest.

## What each friction term does

Error compared with plain friction, driving and drops counted equally. Lower is better.

**RS03, each load left out in turn**

| Model | Error vs plain | Driving | Drops |
|---|---|---|---|
| plain | 1.00 | 0.44° | 5.09° |
| + breakaway friction | 0.66 | 0.46° | 2.70° |
| + friction that grows with load | 0.49 | 0.37° | 1.48° |
| + holding each command (released) | 0.48 | 0.39° | 1.18° |

**RS06**

| Model | Each of 8 loads left out | 200 mm arm left out |
|---|---|---|
| plain | 1.00 | 1.00 |
| + own encoder zero and torque scale per session | 1.01 | 0.97 |
| + breakaway and load friction | 1.12 | 0.95 |
| + torque scale fitted, early arm's length freed | 0.87 | 0.72 |
| + holding each command, own friction with torque off (released) | 0.90 | 0.57 |

Breakaway and load friction do nothing here until the torque scale is right. The last step helps on the unseen arm but not with
the loads left out, so the simpler model above it is about as good as the released one.

**EL05, each load left out in turn**

| Model | Error vs plain | Driving | Drops |
|---|---|---|---|
| plain | 1.00 | 0.33° | 2.29° |
| + breakaway friction | 1.25 | 0.30° | 4.95° |
| + breakaway and load friction | 1.18 | 0.29° | 5.27° |
| + load friction only (released) | 0.94 | 0.30° | 2.57° |

With the breakaway term, the fit predicted that a released 0.244 kg arm would stop at about 29° when it really came to rest
within 3° of the bottom. EL05 does have breakaway friction, since free-shaft tests measured 0.17 N·m. These recordings
just don't pin it down well enough to fit, so the released model lets small loads fall too easily.

## Does the automatic procedure agree?

The three released models were chosen by hand. `actubench identify` was written afterwards and run on the same recordings:

| Motor | Chosen by hand | Chosen automatically | Error vs plain, by hand | Error vs plain, automatic |
|---|---|---|---|---|
| RS03 | breakaway and load friction, commands held | the same | 0.48 | 0.48 |
| RS06 | breakaway and load friction, torque scale refitted, commands held, own friction with torque off, early arm's length freed | load friction, torque scale refitted, own friction with torque off | 0.85 | 0.84 |
| EL05 | load friction | the same | 0.94 | 0.94 |

Scores cover every load left out in turn, plus the 200 mm arm for RS06. There the two models trade places. The automatic one is
better across the 8 loads (0.84 against 0.90), and the hand-made one on the new arm (0.57 against 0.80). The automatic one is
simpler, and it fits both recording dates with the same torque scale, 1.26, without a length factor for the early arm.

**This agreement is partly by design.** We changed how the procedure scores models after seeing its first results, as
[methodology](methodology.md#6-choose-the-model) explains. With a plain average in degrees it picked plain friction for both
RS06 and EL05. EL05 is also a close call, with plain friction at 0.98.

## Blind test

This is the strictest test here. One condition was kept out of everything: no fit used it, and `actubench identify
--final-test` also had to choose the model without it. We picked the hardest conditions, the heaviest load or a new arm.

| Kept out of everything | Model chosen without it | Driving: plain | Driving: chosen | Drops: plain | Drops: chosen |
|---|---|---|---|---|---|
| RS03, 2.29 kg | load friction, torque scale refitted | 0.77° | 0.46° | 8.13° | 5.92° |
| RS06, the whole 200 mm arm | plain friction | 0.56° | 0.55° | 3.06° | 2.90° |
| EL05, 0.584 kg | load friction | 0.48° | 0.45° | 3.23° | 5.89° |

- **RS03 passes**, with a third less error than plain friction on a load 2.5 times heavier than any it had seen.
- **RS06 shows almost no gain.** From the 100 mm recordings alone, nothing beat plain friction by enough to keep. The released model does much better on that
  arm (0.34° and 1.64° above), and its fit didn't use the arm either. But we had looked at the arm's results while designing it.
- **EL05 gets worse in drops.** Driving is about the same, but after a release the model stops the arm in the wrong place.

So don't count on any of these models beyond the loads and arms they were recorded with. If your robot needs a load, record it.

## Compared with BAM's own models

BAM's six models were also fitted to the same RS03 recordings, apart from the kp 25 ones. The best of them, m6,
scored 0.53° on those kp 25 recordings, against 0.54° for plain friction and 0.36° for ActuBench. Those fits used
BAM's multi-worker mode, so see the optimizer note in [methodology](methodology.md#what-is-new-here-and-what-isnt).

## Where the models still fail

- **Drops at the balance point.** In ten drops, gravity at release was almost exactly equal to breakaway friction. Some of
  those arms fell and some stuck, with no visible difference beforehand. The models predict them no better than a coin
  toss, so they are left out of fitting and scoring. They are listed under `bifurcation` in [`configs/`](../configs).
- **The heaviest load is the hardest to predict** for RS03 and EL05, because the fit has to extrapolate to reach it.
- **The RS03 torque scale isn't pinned down by motion.** Values from 1.15 to 1.23 fit about equally well. The model uses 1.17,
  from the slow sweeps.
- **RS06 was recorded on two dates that don't quite agree.** The slow sweeps gave torque scales about 8% apart. It could be a
  different motor unit, an early arm that was shorter than its drawing, or the drive's torque estimate that those sweeps relied
  on. The released model absorbs the difference in a length factor for the early arm, which is not a real measurement. The
  automatic model doesn't need one, which points to the torque estimate.
- **EL05 was recorded with one arm** (75 mm), one damping gain (kd 0.3) and nothing above kp 40. Treat its model as a starting
  point at robot gains.
