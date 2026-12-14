# Model your own actuator

This guide takes you from a motor on a table to a model you can simulate. Plan on an afternoon: about two hours
on the bench, and the fitting runs by itself.

Want to see it first? `actubench demo` runs every step below on a pretend motor, with no hardware.

## Will it work with my motor?

You need a drive that runs this control law itself, with gains you know:

```
torque = kp × (goal − angle) − kd × speed
```

It's usually called MIT mode or impedance control. You also need:

- the angle at the **output** shaft, at 200 Hz or more
- kp and kd in N·m/rad and N·m·s/rad at the output. Motor-side gains must be multiplied by the gear ratio squared
- a torque-off state where the shaft turns freely

Only Robstride motors have been measured so far. Any other drive needs either a small driver (step 2) or recordings
exported to CSV (step 5). If your motor is a hobby servo with unknown internal gains, use
[BAM](https://github.com/Rhoban/bam) instead. It models the servo's own controller.

## 1. Build the bench

Bolt the motor to a table with its axis horizontal, fix an arm to the output, and clamp a weight to the tip.
[bench.md](bench.md) covers parts and **safety, which you should read before powering anything**. Arms for three
motors are in [`hardware/`](../hardware).

Weigh everything and measure from the axis to the centre of the plate. Gravity is the reference for the whole
method, so a 2% error here becomes a 2% error in the model.

## 2. Describe the motor and connect it

```bash
actubench new mymotor --peak-torque 12 --rated-torque 4 --inertia 0.01 --driver-template
```

- `--peak-torque` is the torque limit set in the drive, at the output.
- `--inertia` is the rotor's inertia seen at the output: rotor inertia × gear ratio². A guess within a factor of
  five is fine.

This writes `configs/mymotor.json`, plus `drivers/mymotor.py` with five short methods to fill in. Robstride owners
can skip the template and use `--driver robstride`.

Run all commands from the same folder: either the cloned repository or an empty folder of your own.

## 3. Choose the weights

```bash
actubench plan --motor mymotor --masses 0 0.5 1 2 --lengths 0.1 0.2
```

For every combination it shows the gravity torque, the gains to record with (`--kd` and `--kps`), and the forces on your
arm. Heavier loads need higher gains, or the arm can't follow and the recorder stops. Aim for:

- **at least three weights**, the heaviest reaching 30 to 50% of rated torque
- **two arm lengths**, so that weight on the bearing can be told apart from torque
- forces your printed parts can survive. Two of ours didn't

## 4. Measure the zero and the torque scale

Most drives deliver more or less torque than they say. A slow sweep measures by how much, and no torque sensor is
needed. Hang a medium or heavy weight, let the arm hang, then:

```bash
actubench record --sweep --motor mymotor --driver drivers/mymotor.py \
    --mass 1.0 --arm-mass 0.02 --length 0.1 --kd 1.0
actubench scale --motor mymotor --write
```

Do three or more sweeps with different weights. They should agree within 5%.

It also prints the encoder zero. Pass it to every recording with that arm as `--zero`, and measure it again whenever
you remount the arm. If your encoder forgets its position at power-off, also repeat it after every power cycle.

## 5. Record

Start with no plate and one gentle motion, to check that the arm moves the right way:

```bash
actubench record --motor mymotor --driver drivers/mymotor.py --mass 0 --arm-mass 0.02 --length 0.1 \
    --kd 0.3 --kps 8 --motions up_and_down --zero 0.012
```

Then record everything for each weight and arm. This takes about seven minutes per combination:

```bash
actubench record --motor mymotor --driver drivers/mymotor.py --mass 1.0 --arm-mass 0.02 --length 0.1 \
    --tip-inertia 0.0008 --kd 0.63 --kps 8 15 25 40 --zero 0.012
```

**Already have your own recording software?** Play the [four motions](../actubench/motions.py), save each run as a CSV,
and import it:

```bash
actubench import run1.csv --motor mymotor --motion sin_sin --kp 15 --kd 0.6 --mass 1.0 --arm-mass 0.02 --length 0.1
```

It needs `time`, `angle` and `goal` columns, plus `torque_on` for the release. `--columns` and `--degrees` handle other
names and units.

## 6. Check the recordings

```bash
actubench check --motor mymotor
```

This catches the mistakes that waste the most time: reversed signs, gains in the wrong units, pounds entered as
kilograms, slow logging, and torque clipping. Fix every error before fitting.

Sometimes the same drop is repeated and the arm falls once and sticks once. Chance decided those, so leave them out
with `--mark-close-drops`.

## 7. Identify

```bash
actubench identify --motor mymotor
```

It leaves out each load and each arm length in turn, fits four friction models to the rest, and keeps the simplest one
that predicts the missing recordings well. Then it tests three effects of the drive and fits the winner to everything.

Our three motors took 5, 14 and 24 minutes on 13 cores, with 80 to 172 recordings each. The run can be interrupted and
restarted, and `--quick` gives a rough first look.

Driven motion and free drops count equally. If your robot's motors are always on, add `--drop-weight 0`.

For an unbiased score, keep one condition out of every decision:

```bash
actubench identify --motor mymotor --final-test config:1.0@0.2
```

## 8. Read the report

`out/mymotor/identify/report.md` shows the error on recordings the fit never saw, next to plain friction, separately for
driven motion and drops. It also lists what to distrust.

| What you see | What it usually means |
|---|---|
| No better than plain friction | Use plain friction. It may be all your motor needs, or the weights were too light to show more |
| A wide range on a parameter | The recordings don't pin it down. Add weights or a second arm |
| A value at the edge of its range | Widen `bounds` in the config, or check the units |
| One load much worse than the rest | A measuring mistake in that load, or a loose plate |
| Drops bad, driven motion good | Normal. With the motor off, nothing hides friction errors |

## 9. Use it

The model is in `models/mymotor.json`:

```python
from actubench.actuator import Actuator
motor = Actuator.load("models/mymotor.json")
```

`actubench export --params models/mymotor.json` prints values for MuJoCo, and
[models/README.md](../models/README.md) explains what MuJoCo can and can't represent.

Then check it on your robot. The bench has one joint, steady temperature and modest loads.

## Going further

**One fit with your own settings.** `actubench fit --motor mymotor --variant A3 --holdout config:1.0@0.1 --eval`.
The variants are listed in [model.md](model.md), and `--holdout` takes `config:MASS@LENGTH`, `length:L`, `kp:K`,
`session:DATE` or `none`.

**How recordings are grouped.** The date in the file name is the session, and each session has its own torque scale.
Date, arm length and arm mass together are a mounting, and each mounting has its own encoder zero.
`actubench info --motor mymotor` shows the grouping.

**Recording format.** JSON, gzipped or not, in `data/mymotor/`. Units are SI and radians, with angle 0 hanging down:

```json
{
  "motor": "mymotor", "trajectory": "sin_sin", "kp": 15.0, "kd": 0.6,
  "mass": 1.0, "arm_mass": 0.02, "length": 0.1, "tip_inertia": 0.0008,
  "entries": [
    {"timestamp": 0.0, "position": 0.0, "speed": 0.0, "goal_position": 0.0, "torque_enable": true, "load": 0.0}
  ]
}
```

`load` is the drive's torque reading. It's stored but never used.

**Share your motor.** See [CONTRIBUTING.md](../CONTRIBUTING.md).
