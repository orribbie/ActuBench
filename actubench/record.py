"""Record pendulum motions with any supported drive.

    actubench record --motor mymotor --driver drivers/mymotor.py \
        --mass 1.0 --arm-mass 0.02 --length 0.15 --kd 0.6

    actubench record --motor rs06 --driver robstride --driver-arg model=rs06 --driver-arg id=1 ...

Runs the four motions at every gain in --kps and saves one file per run in the motor's data folder.
--sweep records a slow sweep instead, which `actubench scale` turns into the torque scale.

Read docs/bench.md first. THIS SWINGS A WEIGHT, AND EVERY ABORT CUTS TORQUE SO THE WEIGHT FALLS.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os

from .config import load_config
from .drivers import load_driver
from .motions import MAX_SPEED, MOTIONS, SlowSweep

HOME_SPEED = 0.6         # rad/s, for moving to the start and back
MAX_MISSED = 10          # consecutive unanswered commands before stopping
DEFAULT_KPS = [4, 8, 15, 25, 40]


class Abort(RuntimeError):
    pass


class Recorder:
    """Runs one motion at a time through a connected driver. Angles here are measured from the arm
    hanging straight down; `zero` is what the encoder reads there."""

    def __init__(self, driver, dt=0.004, zero=0.0, max_error=1.2, max_angle=1.9, max_temp=70.0,
                 log=print):
        self.d, self.dt, self.zero, self.log = driver, dt, zero, log
        self.max_error, self.max_angle, self.max_temp = max_error, max_angle, max_temp
        self.missed = 0

    # One command and its safety checks. Returns None for an isolated missed reply.
    def _step(self, goal, kp, kd, on=True, vmax=None):
        s = self.d.command(goal + self.offset, kp, kd) if on else self.d.coast()
        if s is None:
            self.missed += 1
            if self.missed >= MAX_MISSED:
                raise Abort(f"the drive stopped answering ({MAX_MISSED} commands in a row)")
            return None
        self.missed = 0
        q = s.q - self.offset
        if not (math.isfinite(q) and math.isfinite(s.dq)):
            raise Abort("the drive returned a value that is not a number")
        if on and abs(goal - q) > self.max_error:
            raise Abort(f"tracking error {abs(goal - q):.2f} rad > {self.max_error:g}. If the arm only lagged behind, "
                        "this kp is too weak for the load: see --kps in `actubench plan`. If it ran away, angle "
                        "and torque have opposite signs")
        if abs(q) > self.max_angle:
            raise Abort(f"angle {q:.2f} rad beyond ±{self.max_angle:g}")
        if vmax and abs(s.dq) > vmax:
            raise Abort(f"speed {s.dq:.1f} rad/s > {vmax:g}")
        if s.temp is not None and s.temp > self.max_temp:
            raise Abort(f"motor at {s.temp:.0f} °C > {self.max_temp:g}")
        return q, s.dq, s.tau

    def _ramp(self, a, b, kp, kd):
        """Move the setpoint, never step it: a step at high gain slams the arm."""
        n = int(abs(b - a) / HOME_SPEED / self.dt)
        for i in range(n):
            self._step(a + (b - a) * (i + 1) / n, kp, kd)
            self.d.sleep(self.dt)

    def run(self, motion, name, kp, kd, start=0.0):
        """Returns (entries, abort reason or None). Torque is always off afterwards."""
        raw = self.d.read().q - self.zero
        turns = 2 * math.pi * round(raw / (2 * math.pi))    # multi-turn encoders: use the nearest turn
        self.offset = self.zero + turns
        q = raw - turns
        if abs(q) > self.max_angle + 0.1:
            raise Abort(f"the arm reads {math.degrees(q):+.0f}° from hanging. Check the zero "
                        "(docs/your-actuator.md, step 4). Nothing was moved.")
        vmax = MAX_SPEED.get(name, 12.0)
        if self.d.max_speed:
            vmax = min(vmax, 0.9 * self.d.max_speed)
        entries, reason, self.missed = [], None, 0
        try:
            self.d.enable()
            self._ramp(q, start, kp, kd)
            t0 = self.d.now()
            while self.d.now() - t0 < 1.0:                  # settle, so every run starts the same way
                self._step(start, kp, kd)
                self.d.sleep(self.dt)
            self.d.flush()
            t0 = tick = self.d.now()
            while (t := self.d.now() - t0) <= motion.duration:
                goal, on = motion(t)
                s = self._step(goal, kp, kd, on, vmax)
                if s is not None:
                    entries.append(dict(timestamp=t, position=s[0], speed=s[1], load=s[2],
                                        goal_position=float(goal), torque_enable=bool(on)))
                tick += self.dt
                self.d.sleep(tick - self.d.now())
            last = self.d.coast()                           # bring the arm home before letting go
            if last is not None:
                self._ramp(last.q - self.offset, 0.0, kp, kd)
        except Abort as e:
            reason = str(e)
        finally:
            self.d.stop()
        return entries, reason


def save(folder, header, entries, stamp, reason=None):
    if reason:                                              # keep it for diagnosis, out of the fit's reach
        folder, header = os.path.join(folder, "aborted"), dict(header, abort_reason=reason)
    os.makedirs(folder, exist_ok=True)
    name = (f"{stamp}_{header['motor']}_{header['trajectory']}_kp{header['kp']:g}"
            f"_m{header['mass']:g}_l{header['length']:g}.json")
    path = os.path.join(folder, name)
    with open(path, "w") as f:
        json.dump(dict(header, entries=entries), f)
    return path


def tracking(entries):
    e = [abs(x["goal_position"] - x["position"]) for x in entries if x["torque_enable"]]
    return math.degrees(max(e)) if e else 0.0


def add_bench_args(ap):
    g = ap.add_argument_group("what is on the bench")
    g.add_argument("--mass", type=float, required=True, help="everything that moves with the plate [kg]")
    g.add_argument("--arm-mass", type=float, required=True,
                   help="effective arm mass: 2 x weight x distance to its centre of mass / length [kg]")
    g.add_argument("--length", type=float, required=True, help="axis to plate centre [m]")
    g.add_argument("--tip-inertia", type=float, default=0.0,
                   help="the plate's own inertia, 0.5 x mass x (outer radius^2 + inner radius^2) [kg.m^2]")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="actubench record", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--motor", required=True)
    ap.add_argument("--driver", required=True, help="robstride, simulated, or a path to your driver.py")
    ap.add_argument("--driver-arg", action="append", default=[], metavar="KEY=VALUE")
    add_bench_args(ap)
    ap.add_argument("--kd", type=float, required=True, help="damping; `actubench plan` suggests one")
    ap.add_argument("--kps", type=float, nargs="+", default=None,
                    help=f"gains; `actubench plan` suggests them for each load (default {DEFAULT_KPS})")
    ap.add_argument("--motions", nargs="+", choices=list(MOTIONS), default=list(MOTIONS))
    ap.add_argument("--sweep", action="store_true", help="slow sweep for the torque scale, at one kp")
    ap.add_argument("--zero", type=float, default=None,
                    help="encoder reading with the arm hanging, from `actubench scale` (default 0; a sweep "
                         "starts from wherever the arm hangs now)")
    ap.add_argument("--pause", type=float, default=10.0, help="seconds between runs")
    ap.add_argument("--yes", action="store_true", help="skip the safety question")
    a = ap.parse_args(argv)

    if a.kd <= 0:
        raise SystemExit("--kd must be above zero: an undamped arm can resonate and go over the top")
    cfg = load_config(a.motor)
    dargs = dict(kv.split("=", 1) for kv in a.driver_arg)
    simulated = a.driver == "simulated"
    if simulated:
        dargs = dict(mass=a.mass, arm_mass=a.arm_mass, length=a.length, tip_inertia=a.tip_inertia, **dargs)
    drv = load_driver(a.driver, dargs)
    kps = a.kps or ([40.0] if a.sweep else DEFAULT_KPS)
    runs = [("slow_sweep", kp) for kp in kps] if a.sweep else [(m, kp) for kp in kps for m in a.motions]
    G = (a.mass + a.arm_mass / 2) * 9.80665 * a.length
    print(f"{len(runs)} run(s) with {a.mass:g} kg at {a.length * 1000:g} mm ({G:.2f} N.m when horizontal)")
    if not (simulated or a.yes):
        print("The arm will swing to ±90°. An abort or Ctrl-C cuts torque and the weight falls.")
        if input("Motor bolted down, swing path clear, hand on the power switch? [y/N] ").strip().lower() != "y":
            raise SystemExit("stopped, nothing moved")
    guards = cfg.get("guards", {})
    folder = os.path.join(cfg["data_dir"], "sweeps") if a.sweep else cfg["data_dir"]
    clock = datetime.datetime.now()
    drv.connect()
    try:
        if a.zero is None:
            a.zero = drv.read().q if a.sweep else 0.0
        rec = Recorder(drv, cfg["dt"], a.zero, **guards)
        for i, (name, kp) in enumerate(runs):
            motion = SlowSweep() if a.sweep else MOTIONS[name]
            entries, reason = rec.run(motion, name, kp, a.kd)
            header = dict(motor=cfg.motor, trajectory=name, mass=a.mass, arm_mass=a.arm_mass,
                          length=a.length, tip_inertia=a.tip_inertia, kp=kp, kd=a.kd, zero=a.zero,
                          driver=os.path.basename(a.driver))
            stamp = (clock + datetime.timedelta(seconds=10 * i) if simulated
                     else datetime.datetime.now()).strftime("%Y-%m-%d_%H%M%S")
            path = save(folder, header, entries, stamp, reason)
            if reason:
                raise SystemExit(f"ABORTED {name} kp {kp:g}: {reason}\n  partial recording: {path}")
            hz = (len(entries) - 1) / max(entries[-1]["timestamp"], 1e-9)
            print(f"  [{i + 1}/{len(runs)}] {name} kp {kp:g}: {hz:.0f} Hz, largest tracking error "
                  f"{tracking(entries):.1f}° -> {os.path.basename(path)}")
            if i + 1 < len(runs):
                drv.sleep(0.0 if simulated else a.pause)
    finally:
        drv.close()


if __name__ == "__main__":
    main()
