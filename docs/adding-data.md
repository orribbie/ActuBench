# Adding recordings or a new motor

## New recordings for RS03, RS06 or EL05

Put the `.json` files (gzipped or not) in `data/rs03/`, `data/rs06/` or `data/el05/`. They are picked up automatically:

- The date in the file name (`YYYY-MM-DD_HHMMSS_...`) becomes the **session**. Each session has its own torque scale.
- Date, arm length and arm mass together make a **mounting**. Each mounting has its own encoder zero.

`python -m actubench.datainfo --motor rs06` shows how recordings were grouped. If you measured a session's torque scale, add it
to `sessions` in `configs/rs06.json`. Otherwise it is fitted.

## A new motor

1. Copy `configs/rs06.json`, change `motor`, `data_dir` and `tau_fw_max` (the drive's torque limit), and empty
   `sessions`, `bifurcation` and `length_scale_mounts`.
2. Set the `armature` bounds around the rotor inertia you expect.
3. Record at least three loads on two arm lengths.

## Recording format

```json
{
  "motor": "rs06", "trajectory": "sin_sin", "kp": 15.0, "kd": 0.62, "vin": 54.3,
  "mass": 0.927, "arm_mass": 0.0184, "length": 0.1, "tip_inertia": 0.00074,
  "entries": [
    {"timestamp": 0.0, "position": 0.0, "speed": 0.0, "goal_position": 0.0,
     "torque_enable": true, "load": 0.0}
  ]
}
```

Units are SI and radians, with position 0 hanging straight down. `goal_position` is the setpoint that was
actually sent. `load` is the drive's torque reading, kept for reference only.

## Fitting

```bash
# Hold a condition out to see how well the model generalizes
python -m actubench.fit --motor rs06 --variant A6 --holdout length:0.2 --popsize 40 --seed 0 --eval
python -m actubench.fit --motor rs06 --variant A6 --holdout length:0.2 --popsize 40 --seed 1 --eval

# Then fit everything
python -m actubench.fit --motor rs06 --variant A6 --holdout none --popsize 40 --out models/rs06.json
```

`--holdout` takes `config:MASS@LENGTH`, `length:L`, `kp:K`, `session:DATE` or `none`. Always run several seeds and keep
the best, since some runs settle in a worse solution. `--popsize 40` makes that rarer on RS06.

If drops at some load land right at the breakaway point, so that repeats of the same drop disagree, list them under
`bifurcation`. They are then left out of the fit and reported separately.
