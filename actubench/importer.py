"""Bring in recordings made with your own software.

From the command line, one CSV per run with columns time, angle, goal and optionally speed, torque_on:

    actubench import run1.csv --motor mymotor --motion sin_sin --kp 15 --kd 0.6 \
        --mass 1.0 --arm-mass 0.02 --length 0.15 [--degrees] [--columns time=t angle=pos goal=cmd]

From Python:

    from actubench.importer import write_log
    write_log("data/mymotor", motor="mymotor", motion="sin_sin", t=t, angle=q, goal=goal,
              kp=15, kd=0.6, mass=1.0, arm_mass=0.02, length=0.15)

Angles are from hanging straight down, positive in the direction of positive torque.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import os
import re

import numpy as np

from .config import load_config
from .record import add_bench_args, save


def write_log(folder, *, motor, motion, t, angle, goal, kp, kd, mass, arm_mass, length, tip_inertia=0.0,
              speed=None, torque_on=None, stamp=None):
    t, angle, goal = (np.asarray(x, float) for x in (t, angle, goal))
    if not (len(t) == len(angle) == len(goal)) or len(t) < 10:
        raise ValueError("time, angle and goal need the same length (at least 10 samples)")
    if not all(np.isfinite(x).all() for x in (t, angle, goal)):
        raise ValueError("time, angle or goal has missing values")
    if (np.diff(t) <= 0).any():
        raise ValueError("time must increase at every row")
    t = t - t[0]
    speed = np.gradient(angle, t) if speed is None else np.asarray(speed, float)
    on = np.ones(len(t), bool) if torque_on is None else np.asarray(torque_on).astype(float) > 0.5
    if motion == "lift_and_drop" and on.all():
        raise ValueError("a lift_and_drop recording needs torque_on going to 0 at the release")
    entries = [dict(timestamp=float(a), position=float(b), speed=float(c), load=0.0, goal_position=float(d),
                    torque_enable=bool(e)) for a, b, c, d, e in zip(t, angle, speed, goal, on)]
    header = dict(motor=motor, trajectory=motion, mass=mass, arm_mass=arm_mass, length=length,
                  tip_inertia=tip_inertia, kp=kp, kd=kd)
    stamp = stamp or datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    path = save(folder, header, entries, stamp)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="actubench import", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--motor", required=True)
    ap.add_argument("--motion", required=True,
                    help="lift_and_drop for a release, slow_sweep for a sweep, otherwise any name")
    ap.add_argument("--kp", type=float, required=True, help="[N.m/rad at the output]")
    ap.add_argument("--kd", type=float, required=True, help="[N.m.s/rad at the output]")
    add_bench_args(ap)
    ap.add_argument("--columns", nargs="+", default=[], metavar="NAME=COLUMN")
    ap.add_argument("--degrees", action="store_true", help="angles and speeds are in degrees")
    ap.add_argument("--date", default=None, help="YYYY-MM-DD_HHMMSS (default: from the file name, else now)")
    a = ap.parse_args(argv)
    cfg = load_config(a.motor)
    names = {k: k for k in ("time", "angle", "goal", "speed", "torque_on")}
    names.update(kv.split("=", 1) for kv in a.columns)
    with open(a.csv, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"{a.csv} is empty")
    missing = [names[k] for k in ("time", "angle", "goal") if names[k] not in rows[0]]
    if missing:
        raise SystemExit(f"{a.csv} has no column {missing}; it has {list(rows[0])}. Map them with --columns")
    word = {"true": 1.0, "false": 0.0}
    col = lambda k: (np.array([word.get(r[names[k]].strip().lower(), None) if r[names[k]].strip().lower() in word  # noqa: E731
                               else float(r[names[k]]) for r in rows]) if names[k] in rows[0] else None)
    u = np.pi / 180 if a.degrees else 1.0
    m = re.search(r"\d{4}-\d{2}-\d{2}_\d{6}", os.path.basename(a.csv))
    speed = col("speed")
    folder = os.path.join(cfg["data_dir"], "sweeps") if a.motion == "slow_sweep" else cfg["data_dir"]
    try:
        path = write_log(folder, motor=cfg.motor, motion=a.motion, t=col("time"), angle=col("angle") * u,
                         goal=col("goal") * u, speed=None if speed is None else speed * u,
                         torque_on=col("torque_on"), kp=a.kp, kd=a.kd, mass=a.mass, arm_mass=a.arm_mass,
                         length=a.length, tip_inertia=a.tip_inertia, stamp=a.date or (m.group(0) if m else None))
    except ValueError as e:
        raise SystemExit(f"{a.csv}: {e}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
