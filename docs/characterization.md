# Free-shaft characterization

Before any load was attached, each motor went through a set of tests with nothing on the output shaft.
One pass takes about two hours per motor and needs only the motor, a power supply and a CAN adapter.

| | EL05 | RS06 | RS03 |
|---|---|---|---|
| Rated / peak torque (datasheet) | 1.8 / 6 N·m | 11 / 36 N·m | 20 / 60 N·m |
| Gear ratio | 9:1 | 9:1 | 9:1 |
| Breakaway torque | 0.168 N·m | 0.428 N·m | 1.26 N·m |
| Sliding friction | 0.038 N·m | 0.132 N·m | 0.263 N·m |
| Viscous friction | 0.0014 N·m·s/rad | 0.0075 N·m·s/rad | 0.0253 N·m·s/rad |
| Reflected rotor inertia | 0.0086 kg·m² | 0.0282 kg·m² | 0.119 kg·m² |
| Transport delay | 1.5 ms | 1.35 ms | 1.30 ms |
| Closed-loop natural frequency | 11.3 Hz | 12.1 Hz | 7.8 Hz |
| Closed-loop damping ratio | 0.83 | 0.75 | 0.67 |
| Position resolution | – | 0.00038 rad | 0.00038 rad |

Notes:

- **One unit of each motor was tested.** Values are averages of 2 or 3 runs, except the EL05 inertia and
  closed-loop rows, which come from a single run.
- **Torques are in the drive's own units**, based on the datasheet torque constant.
- The closed-loop rows depend on the gains used: RS06 at kp 100 / kd 2, RS03 at kp 150 / kd 4. They are
  not properties of the motor alone. The RS03 frequency is probably biased high by the simple two-pole fit.

Machine-readable values: [`characterization/free_shaft.yaml`](../characterization/free_shaft.yaml).

## The tests

Run one with `python run_test.py --model rs06 --test t3 --unit A --id 1` from `bench/`, then
`python analyze.py runs/<folder>`. Run t3 before t9, because the inertia fit subtracts the friction it measured.

| Test | What it does | What it gives |
|---|---|---|
| t0 | communication check, small steps | latency, noise, resolution |
| t2 | torque ramped slowly until the shaft moves, 8 positions, both directions | breakaway torque |
| t3 | constant speeds, both directions | sliding and viscous friction |
| t5 | position steps of several sizes | rise time, overshoot |
| t6 | chirp | bandwidth |
| t7 | speed-mode response | speed-loop lag, acceleration limits |
| t9 | torque pulses | rotor inertia |
| t14 | broadband signal | second-order servo model, checked on held-out data |

## How this compares with the pendulum

| | RS03 free | RS03 pendulum | RS06 free | RS06 pendulum | EL05 free | EL05 pendulum |
|---|---|---|---|---|---|---|
| Rotor inertia, kg·m² | 0.119 | 0.0735 | 0.0282 | 0.0203 | 0.0086 | 0.0082 |
| Sliding friction, N·m | 0.263 | 0.350 | 0.132 | 0.217 | 0.038 | 0.022 |
| Breakaway friction, N·m | 1.26 | 0.631 | 0.428 | 0.309 | 0.168 | not modelled |

EL05's inertia agrees within 5%. Everything else differs by a factor of 1.3 to 2, and the cause isn't known. Different torque units explain only
part of it: converting the free-shaft values to real torque would widen the inertia gap. The pendulum
values are the ones that reproduce motion under load, so those are the released models. Treat the
free-shaft values as a quick first estimate.

## Lessons

- **Detect motion from position, not speed.** RS06 speed noise at rest is 0.064 rad/s. A speed threshold
  below that triggered early and gave a breakaway torque lower than the sliding friction, which is impossible.
- **Sample pulses densely.** Torque pulses logged at 44 Hz gave 0.0186 kg·m² for RS06. At 500 Hz the same
  test gave 0.0282, with excellent repeatability both times. Repeatable isn't the same as right.
