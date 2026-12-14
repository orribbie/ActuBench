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

## 2. Set the zero and check the torque scale

`bench/zero_pendulum.py` sweeps the loaded arm slowly up and down around the bottom. Averaging the two
directions cancels friction, which leaves the gravity curve. Its phase gives the true hanging position
and its height shows how the drive's torque reading compares with the real torque.

This reading is a check on the setup and a starting point for the fit. For RS06 it turned out not to be
the right number for simulation: the sweep suggests a torque scale of 1.15, but the motion fits 1.24.
Part of the gap is that the torque the drive reports and the torque it was commanded differ by about 9%.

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

## Differences from BAM

[BAM](https://github.com/Rhoban/bam) established this method for servos. These are the changes that mattered here:

| | BAM models | ActuBench |
|---|---|---|
| Torque scale | on the stiffness term (its Unitree actuator) | on the whole controller output |
| Friction terms | six fixed combinations, m1 to m6 | breakaway, load and viscous terms that can be switched on one by one |
| Friction with torque off | same as powered | can differ (RS06: 0.82×) |
| Encoder zero | one per fit | one per arm mounting |

Two things to know if you compare against BAM yourself:

- In the version used here (commit `b820748`), `fit.py --method cmaes` with more than one worker runs
  Optuna's default sampler instead of CMA-ES, because the study is reloaded without the sampler. On
  this data that raised the spread between seeds from under 0.01° to 0.13–0.19°.
- The baseline in this repo is fitted with the same CMA-ES code as the full model, so the
  comparison is about the model and not the optimizer.
