# ActuBench

**Put your robot's motor on a pendulum bench, and get a model of it you can simulate.**

[![tests](https://github.com/orribbie/ActuBench/actions/workflows/tests.yml/badge.svg)](https://github.com/orribbie/ActuBench/actions/workflows/tests.yml)
[![license](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

A robot policy trained in simulation is only as good as the motor model it was trained on. Most
simulators treat a joint as a perfect torque source with constant friction. Real motors stick,
slip, drag harder under load, and don't deliver exactly the torque you ask for.

ActuBench measures those effects for **your** actuator. Hang a weight on an arm, let the motor swing it, and
it works out which friction effects matter, fits them, and tests the result on loads it has never seen. All you
need is a drive with known position gains, a few weights and a printed arm.

It comes with three worked examples, the **Robstride RS03, RS06 and EL05**, including all raw data. Models from
this project run on a real bipedal robot.

![A released RS06 arm: measured, plain friction and ActuBench](assets/free_swing.gif)

*An RS06 lifts 1.14 kg on a 200 mm arm and lets go. Both models were fitted on a 100 mm arm and have
to predict this one.*

## Try it without hardware

```bash
git clone https://github.com/orribbie/ActuBench && cd ActuBench
pip install -e ".[plots]"
actubench demo --fast
```

The demo runs the whole procedure on a pretend motor with known friction, then prints the values it found next to the true
ones. It takes about three minutes on a 14-core computer and longer on a smaller one.

## Model your own actuator

```bash
actubench new mymotor --peak-torque 12 --inertia 0.01 --driver-template     # describe the motor
actubench plan --motor mymotor --masses 0 0.5 1 2 --lengths 0.1 0.2         # choose safe, useful weights
actubench record --sweep --motor mymotor --driver drivers/mymotor.py ...    # slow sweep with a known weight
actubench scale --motor mymotor --write                                     # gives true torque per commanded torque
actubench record --motor mymotor --driver drivers/mymotor.py ...            # swing each weight
actubench check --motor mymotor                                             # catch wrong signs and units
actubench identify --motor mymotor                                          # choose, fit and test the model
```

**[Follow the step-by-step guide →](docs/your-actuator.md)**

- **Your drive:** the Robstride driver is built in. For another brand, fill in five short methods.
- **Your own recording software:** export CSV files and use `actubench import`.
- **What you get:** a model file, a report with plots, and a list of what to distrust.

Your drive has to run `torque = kp × (goal − angle) − kd × speed` with gains you know, often called MIT mode. For
hobby servos, use [BAM](https://github.com/Rhoban/bam).

## Use the model

```python
from actubench.actuator import Actuator

rs06 = Actuator.load("models/rs06.json")
tau_m = rs06.motor_torque(q, dq, q_goal, kp, kd)            # what the drive really produces
limit = rs06.friction_limit(dq, tau_m, tau_gravity, load)   # the most friction can resist
dq = rs06.step_velocity(dq, tau_m - tau_gravity, J, h, limit)
```

`actubench export` gives the values for MuJoCo. [models/README.md](models/README.md) explains the mapping.

## Results on three motors

Average angle error over full 6-second recordings that were **left out of the fit**. Plain friction is sliding plus viscous
friction, which is what most simulators offer, fitted to the same recordings.

| Left out of the fit | Motor driving: plain → ActuBench | Free drops: plain → ActuBench |
|---|---|---|
| RS03: each of 5 loads in turn | 0.44° → **0.39°** | 5.09° → **1.18°** |
| RS06: each of 8 loads in turn | 0.58° → **0.46°** | **2.90°** → 3.35° |
| RS06: the whole 200 mm arm | 0.56° → **0.34°** | 3.06° → **1.64°** |
| EL05: each of 4 loads in turn | 0.33° → **0.30°** | **2.29°** → 2.57° |

While the motor is driving, ActuBench is more accurate for all three. After a release it helps a lot on RS03 and on RS06's long
arm, but not on average for RS06's loads or EL05.

**A stricter blind test** kept the hardest condition out of every decision too, not only out of the fit. RS03 still beat plain
friction clearly on its heaviest load (0.77° → 0.46° while driving). RS06 on the new arm was about the same as plain friction,
and EL05 was worse in drops at its heaviest load. Two lessons: record the loads you care about instead of extrapolating, and
expect plain friction to be a strong baseline once it's fitted properly. The toolkit tells you when it's all you need.

`python scripts/reproduce_results.py` recomputes the table in about fifteen seconds. [docs/results.md](docs/results.md) has every
load, what each friction term contributes, and where the models still fail.

![Measured and simulated angle on held-out recordings](assets/heldout_traces.png)

## What the models look like

| | RS03 | RS06 | EL05 |
|---|---|---|---|
| Reflected rotor inertia | 0.0735 kg·m² | 0.0203 kg·m² | 0.0082 kg·m² |
| True torque per commanded N·m | 1.17 | 1.24 | 1.24 |
| Sliding friction | 0.35 N·m | 0.22 N·m | 0.022 N·m |
| Breakaway friction | 0.63 N·m | 0.31 N·m | not modelled |
| Viscous friction | ≈ 0 | 0.018 N·m·s/rad | 0.013 N·m·s/rad |
| Extra friction per newton of load | 0.018 N·m | 0.001 N·m | 0.005 N·m |
| Command delay | under 2 ms | under 2 ms | about 2 ms |

## How it works

```mermaid
flowchart LR
    A["Bench<br/>known weight on an arm"] --> B["Record<br/>4 motions, several gains"]
    B --> C["Simulate the same<br/>commands and load"]
    C --> D["Compare angles"]
    D -- "CMA-ES adjusts<br/>the parameters" --> C
    D --> E["Test on loads and arms<br/>the fit never saw"]
```

A weighed plate on an arm of known length gives a torque that can be calculated, so gravity is the
reference and no torque sensor is needed. The motor drives the arm through four motions, and the fit searches
for the parameters that make a simulated arm follow the recorded angle.

Every candidate model is judged on loads and arm lengths it was not fitted on, and extra friction terms are
kept only if they earn their place there.

What we learned from these three motors:

1. **The torque error scales the whole controller.** The drives deliver 17–24% more torque than commanded, and that
   applies to the damping term as well as the stiffness term.
2. **Breakaway friction decides drops.** It settles whether a released joint falls or stays put. On RS03 it cut the error in
   drops from 5.1° to 2.7°.
3. **Friction can grow with load.** On RS03 that took drops down to 1.5° and improved driven motion too.
4. **Different motors need different terms.** The same breakaway term that helped RS03 made EL05 worse, which is why
   the toolkit tests each one instead of always using the richest model.

Full write-up: [methodology, and what's new compared with BAM and others](docs/methodology.md) · [model equations](docs/model.md) ·
[free-shaft characterization](docs/characterization.md) · [bench and safety](docs/bench.md)

## What's inside

| Folder | Contents |
|---|---|
| `actubench/` | The toolkit: recorder, checks, simulator, fitter, model selection, report |
| `actubench/drivers/` | Robstride driver, simulated motor, and a template for yours |
| `docs/` | Guides and write-ups |
| `models/`, `data/`, `configs/` | The three worked examples: models, 370 raw recordings at 250 Hz, settings |
| `characterization/`, `bench/` | Friction, inertia and bandwidth measured without a load, and the scripts for it (Robstride only) |
| `hardware/` | Printable arms and brackets |

## Limitations

- **The numbers here come from the bench.** Results from the robot aren't part of this repository.
- **Only Robstride motors have been measured.** Other brands need a driver or CSV files, and nobody has tried one yet. The
  toolkit's recorder and its torque sweep have run on a simulated motor, not on a real one.
- **The left-out tests also guided the design.** The three models were chosen by comparing candidates on these same tests, so the
  table above is optimistic. The blind test isn't, and there only RS03 kept its lead.
- **Don't extrapolate.** The models are only supported for the loads and arm lengths that were recorded.
- **EL05 is the least tested model.** It was recorded with one 75 mm arm, one damping gain (kd 0.3) and no
  robot-level stiffness. It doesn't model breakaway friction, so it releases small loads too easily.
- **The load range is modest.** RS03 was tested up to 2.3 N·m of gravity torque (rated 20), RS06 up to 4.5
  (rated 11) and EL05 up to 0.44 (rated 1.8).
- **RS03 was only measured with one arm length.** Its load-dependent friction could follow the
  weight on the bearing or the torque through the gears. This data can't tell which.
- **Near-tie drops are not predicted.** Ten releases sat right at the point where friction and gravity balance, and the arm
  stuck or fell unpredictably. They are left out of the fits and the scores.
- **Two methods disagree on inertia.** Free-shaft tests give 0.119 and 0.028 kg·m² for RS03 and RS06,
  against 0.074 and 0.020 from the pendulum. The cause is unknown. For EL05 the two agree within 5%.

## Contributing

Models of other motors are very welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Credits

ActuBench builds on [BAM: Better Actuator Models](https://github.com/Rhoban/bam) by Marc Duclusaud and
Grégoire Passault (Rhoban), which introduced this pendulum method for servo actuators. The
friction-as-a-limit integration step, the four test motions and the baseline models come from BAM. If you
use this work, please cite their paper too:

> M. Duclusaud, G. Passault, V. Padois, O. Ly. *Extended Friction Models for the Physics Simulation of
> Servo Actuators.* ICRA 2025. [arXiv:2410.08650](https://arxiv.org/abs/2410.08650)

Licensed under [Apache 2.0](LICENSE). Not affiliated with Robstride or Rhoban.
