# Methodology

The goal is a motor model that predicts motion it wasn't fitted to. The steps are: put a known load on
the motor, record motion, find the parameters that reproduce it in simulation, then test on recordings
that were held back.

## 1. A load you can calculate

A plate of mass *m* on an arm of length *L* needs a torque of *m·g·L·sin(q)* to hold at angle *q*. That
gives an external reference, so no torque sensor is needed.

Arms are weighed and their centre of mass is taken from the CAD model. Each plate's own rotational
inertia is included too: a 6-inch, 5 lb plate adds 0.0068 kg·m², a third of the RS06 rotor's inertia.

**Use at least two arm lengths.** With one length, friction that follows the weight on the bearing and
friction that follows the torque through the gears look the same. RS06 was recorded at 100 and 200 mm.
RS03 only has 100 mm so far.

## 2. Measure the zero and the torque scale

The loaded arm is swept slowly up and down around the bottom (`actubench record --sweep`, then `actubench scale`).
The commanded torque is known, because the drive computes it as `kp × (goal − angle) − kd × speed`. It has to carry
gravity plus friction, and friction changes sign with the direction. Averaging the two directions at each angle
cancels it and leaves the gravity curve:

- its **phase** gives the angle where the arm really hangs
- its **height**, compared with *m·g·L*, gives the true torque per commanded torque

On the simulated motor this recovers scales from 0.85 to 1.4 within 0.1%. It hasn't been tried on a real motor yet.
For RS03, RS06 and EL05 we used an earlier version that read the drive's own torque estimate
(`bench/zero_pendulum.py`). For RS06 that turned out not to be the right number: it suggested 1.15, but the motion
fits 1.24. Part of the gap is that the reported and commanded torque differ by about 9%, which is why the sweep now uses the
commanded one.

`actubench check` makes a rough independent estimate from the ordinary recordings, by fitting gravity, inertia and
friction together. For our three motors it gives 1.23, 1.26 and 1.25, within 5% of the values used in the models
for RS03 (1.17), RS06 (1.24) and EL05 (1.24).

## 3. Record

Four 6-second motions, logged at 250 Hz:

| Motion | What it shows |
|---|---|
| Slow up and down | static friction, gravity balance |
| Multi-sine | a mix of speeds and loads |
| Fast chirp, sin(t²), up to about 13 rad/s | inertia, delay, behaviour at speed |
| Lift, then release | friction with the motor out of the picture |

Each runs at kp 4 to 40, where friction is clearly visible in the motion. Robot-level gains (kp 100 to
290) are recorded too, but they carry little information about friction because the controller hides it.

Only the commanded angle, measured angle, measured speed and the torque on/off flag are used. **The
drive's torque reading is not.** In fast motion it showed as little as 23% of the commanded torque.

## 4. Fit

The simulator gets the same commands, gains, load and starting state as the recording, and integrates
the arm forward for the whole 6 seconds. Nothing is corrected along the way, so errors add up and a
wrong parameter shows.

The score is the mean absolute angle error per recording, averaged over recordings. CMA-ES searches for
the parameters that minimise it (5 for the baseline, 10 for RS03, 15 for RS06, 8 for EL05). All candidates and recordings are simulated together in NumPy, so a
fit takes about a minute on 14 cores. Several random seeds are run, because some fits settle in a worse solution.

Besides the motor parameters, the fit includes a small encoder zero error for each time an arm was
mounted. That belongs to the bench and is thrown away afterwards.

## 5. Test on what the fit never saw

Holding out random recordings would be too easy, since nearly identical ones would remain in the fit.
Whole conditions are held out instead:

- every recording at one load
- every recording at one gain
- every recording on one arm length

For the RS06 arm-length test, the new arm's encoder zero is calibrated on the test recordings with all
motor parameters frozen. That makes the score optimistic by at most 0.03°.

## 6. Choose the model

More friction terms always fit the training recordings better, so that can't be the test. `actubench identify` decides on the
recordings left out:

1. Fit four friction models: sliding and viscous friction, then with load-dependent friction, with breakaway friction, and
   with both. Each load and each arm length is left out in turn. Keep the simplest model within 3% of the best.
2. Try three drive effects: holding commands, different friction with torque off, and a refitted torque scale. Add the best
   one if it lowers the error by more than 3%, then try the rest again. When any is kept, compare the four friction models
   once more, because the effects can change which friction terms matter.
3. Fit the winner to everything.

**The score** is the error compared with plain friction: a ratio for each condition left out, averaged geometrically, with
driven motion and drops counted equally. We first used the plain average in degrees and changed it after seeing the results.
On RS06, drops were a third of the recordings but 70–90% of the error, so a few of them decided everything. If your robot's
motors are always on, `--drop-weight 0` judges driven motion only.

**Seeds.** Of several random restarts, the one with the lowest *training* error is used, so the recordings left out never pick
the seed. They do pick the model, though. `--final-test` keeps one condition out of every decision and scores it once at
the end.

The three released models were chosen by hand, before this procedure existed.
[results.md](results.md#does-the-automatic-procedure-agree) compares the two.

## What is new here, and what isn't

**Not new.** The core idea comes from [BAM](https://github.com/Rhoban/bam): swing a known weight, replay the recording in
simulation, and let CMA-ES adjust the parameters until the angles match. So do the four motions, the mean-angle-error score,
and treating friction as a limit that can stop the joint but never push it. The friction terms are textbook, and averaging two
sweep directions to cancel friction is a standard trick.

**Different from BAM.**

| | BAM | ActuBench |
|---|---|---|
| Made for | servos, with classes for a few other drives | drives with known position gains (MIT mode) |
| Torque error of the drive | on the stiffness term, in its Unitree class | on the whole controller output, stiffness and damping |
| Friction | six fixed combinations, m1 to m6 | terms switched on one by one, kept only if they help |
| Friction with torque off | same as powered | can differ (RS06: 0.82×) |
| Encoder zero, torque scale | one per fit | one zero per arm mounting, one scale per session |
| Testing | its guide leaves out one gain | leaves out whole loads and arm lengths |
| Choosing the model | by comparing the six fits yourself | automatic, simplest model close to the best |
| Fitter | one candidate at a time, through Optuna | written from scratch, a whole generation of candidates at once |

BAM covers far more motors, and its richer models include friction that depends on the direction of the load, which this one
doesn't have.

**Other approaches.**

- [PACE](https://arxiv.org/abs/2509.06342) (ETH Zürich) also fits joint angles with CMA-ES, but on the whole robot with its legs
  in the air. It's quicker to apply to a finished robot and has been shown to transfer policies. Its friction is sliding
  plus viscous, and it assumes the drive delivers the torque it's asked for. Known weights are what let a bench measure that
  error, and friction under load.
- [Actuator networks](https://arxiv.org/abs/1901.08652) learn the motor's response with a neural network. They can capture
  effects nobody thought of, but need measured joint torque and don't give you parameters to put in a simulator.

Two things to know if you compare against BAM yourself:

- In the version used here (commit `b820748`), `fit.py --method cmaes` with more than one worker runs
  Optuna's default sampler instead of CMA-ES, because the study is reloaded without the sampler. On
  this data that raised the spread between seeds from under 0.01° to 0.13–0.19°.
- The baseline in this repo is fitted with the same CMA-ES code as the full model, so the
  comparison is about the model and not the optimizer.
