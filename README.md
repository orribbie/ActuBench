# ActuBench

**Simulation-ready models of quasi-direct-drive (QDD) robot motors, identified on a pendulum bench.**

[![tests](https://github.com/orribbie/ActuBench/actions/workflows/tests.yml/badge.svg)](https://github.com/orribbie/ActuBench/actions/workflows/tests.yml)
[![license](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

A robot policy trained in simulation is only as good as the motor model it was trained on. Most
simulators treat a joint as a perfect torque source with constant friction. Real QDD motors stick,
slip, drag harder under load, and don't deliver exactly the torque you ask for.

ActuBench measures those effects and turns them into parameters you can put in a simulator. It
covers the **Robstride RS03, RS06 and EL05** and includes the raw data, the fitting code and the fitted
models. Models from this project run on a real bipedal robot.

![A released RS06 arm: measured, baseline and ActuBench](assets/free_swing.gif)

*An RS06 lifts 1.14 kg on a 200 mm arm and lets go. Both models were fitted on a 100 mm arm and have
to predict this one.*

## Results

Every number is the average angle error over full 6-second recordings that were **left out of the fit**.

| Left out of the fit | BAM-style baseline | ActuBench |
|---|---|---|
| RS03: each of 5 loads in turn | 1.78° | **0.62°** |
| RS03: all recordings at kp 25 | 0.54° | **0.36°** |
| RS06: the whole 200 mm arm | 1.43° | **0.79°** |
| RS06: 0.927 kg at 200 mm | 1.17° | **0.94°** |
| EL05: all recordings at kp 25 | 0.57° | **0.43°** |
| EL05: each of 4 loads in turn | **0.82°** | 0.85° |

EL05 is the mixed result. ActuBench wins on three of its four loads but loses on the heaviest, which
the fit had to extrapolate to.

The baseline is sliding plus viscous friction with one torque scale, refitted on the same recordings
with the same optimizer. `python scripts/reproduce_results.py` recomputes the table in about ten
seconds. See [docs/results.md](docs/results.md) for what each ingredient contributes and where the
models still fail.

![Measured and simulated angle on held-out recordings](assets/heldout_traces.png)

## The models

| | RS03 | RS06 | EL05 |
|---|---|---|---|
| Reflected rotor inertia | 0.0735 kg·m² | 0.0203 kg·m² | 0.0082 kg·m² |
| True torque per commanded N·m | 1.17 | 1.24 | 1.24 |
| Sliding friction | 0.35 N·m | 0.22 N·m | 0.022 N·m |
| Breakaway friction | 0.63 N·m | 0.31 N·m | not modelled |
| Viscous friction | ≈ 0 | 0.018 N·m·s/rad | 0.013 N·m·s/rad |
| Extra friction per newton of load | 0.018 N·m | 0.001 N·m | 0.005 N·m |
| Command delay | 0.4 ms | 0.8 ms | 1.8 ms |

Use a model in your own simulator:

```python
from actubench.actuator import Actuator

rs06 = Actuator.load("models/rs06.json")
tau_m = rs06.motor_torque(q, dq, q_goal, kp, kd)            # what the drive really produces
limit = rs06.friction_limit(dq, tau_m, tau_gravity, load)   # the most friction can resist
dq = rs06.step_velocity(dq, tau_m - tau_gravity, J, h, limit)
```

[models/README.md](models/README.md) explains the MuJoCo mapping.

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
reference. The motor drives the arm through four motions, and the fit searches for the parameters
that make a simulated arm follow the recorded angle. The motor's own torque reading is never used,
because it is badly wrong during fast motion.

Four things mattered on RS03 and RS06:

1. **The torque error scales the whole controller.** The drive delivers 17–24% more torque than
   commanded, and that applies to the damping term as well as the stiffness term.
2. **Breakaway friction is higher than sliding friction.** It decides whether a released joint falls or
   stays put. Adding it cut RS03's error on unseen loads from 1.78° to 1.11°.
3. **RS03 friction grows with load.** Adding that took it from 1.11° to 0.70°.
4. **The drive holds each command until the next one arrives.** My first version blended
   between commands. Holding them took it to 0.62°.

EL05 is different. Load-dependent friction helped there at gains the fit never saw, but breakaway friction
and holding commands both made it worse.

Full write-up: [methodology](docs/methodology.md) · [model equations](docs/model.md) ·
[free-shaft characterization](docs/characterization.md) · [bench and safety](docs/bench.md)

## Quick start

```bash
git clone https://github.com/orribbie/ActuBench && cd ActuBench
pip install -e ".[plots]"

python scripts/reproduce_results.py                                        # the results table
python -m actubench.evaluate --motor rs06 --params models/rs06.json        # detailed scores for one model
python -m actubench.fit --motor rs03 --variant A5 --holdout kp:25 --eval   # fit it yourself, about a minute
python tests/run_all.py --quick
```

To model another motor, see [docs/adding-data.md](docs/adding-data.md).

## What's inside

| Folder | Contents |
|---|---|
| `actubench/` | Simulator, fitter, evaluator and the drop-in `Actuator` class |
| `models/` | Released RS03, RS06 and EL05 models, plus the held-out fits behind the results |
| `data/` | 370 raw recordings (118 RS03, 172 RS06, 80 EL05) at 250 Hz |
| `bench/` | CAN driver, pendulum recorder and free-shaft test suite |
| `characterization/` | Friction, inertia and bandwidth measured without a load, for RS03, RS06 and EL05 |
| `hardware/` | Printable arms and brackets |

## Limitations

- **The numbers here come from the bench.** Results from the robot aren't part of this repository.
- **The held-out tests also guided the design.** I chose the final model variants by comparing them
  on the tests above, so expect somewhat larger errors on completely new data.
- **On RS03 the gain is mostly in free swings.** While the motor is driving, RS03 is about as good as the
  baseline, and slightly worse with the two heaviest plates. RS06 improves in both cases.
- **EL05 is the least tested model.** It was recorded with one 75 mm arm, one damping gain (kd 0.3) and no
  robot-level stiffness. It doesn't model breakaway friction, so it releases small loads too easily.
- **The load range is modest.** RS03 was tested up to 2.3 N·m of gravity torque (rated 20), RS06 up to 4.5
  (rated 11) and EL05 up to 0.44 (rated 1.8).
- **RS03 was only measured with one arm length.** Its load-dependent friction could follow the
  weight on the bearing or the torque through the gears. This data can't tell which.
- **Near-tie drops are not predicted.** Ten releases sat right at the point where friction and
  gravity balance, and the arm stuck or fell unpredictably. They are left out of the fits and the scores.
- **Two methods disagree on inertia.** Free-shaft tests give 0.119 and 0.028 kg·m² for RS03 and RS06,
  against 0.074 and 0.020 from the pendulum. The cause is unknown. For EL05 the two agree within 5%.

## Credits

ActuBench builds on [BAM: Better Actuator Models](https://github.com/Rhoban/bam) by Marc Duclusaud and
Grégoire Passault (Rhoban), which introduced this pendulum method for servo actuators. The
friction-as-a-limit integration step, the four test motions and the baseline models come from BAM. If you
use this work, please cite their paper too:

> M. Duclusaud, G. Passault, V. Padois, O. Ly. *Extended Friction Models for the Physics Simulation of
> Servo Actuators.* ICRA 2025. [arXiv:2410.08650](https://arxiv.org/abs/2410.08650)

Licensed under [Apache 2.0](LICENSE). Not affiliated with Robstride or Rhoban.
