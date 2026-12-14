"""The whole procedure on a pretend motor, so you can see it work before touching hardware.

    actubench demo --fast          # about three minutes on 13 cores, writes to ./actubench-demo
    actubench demo                 # leaves out every load and arm in turn instead of three: twice as long

The pretend motor has known friction and inertia and delivers 15% more torque than it is asked for.
At the end the recovered values are printed next to the true ones.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys

from .config import PKG_ROOT
from .drivers.simulated import TRUE
from .plan import G, inertia, suggest_kd, usable_kps

# Weight kg, arm mm, encoder zero of that mounting (rad). The lightest one is too light to fall when released
# and the others clearly fall. Weights in between would be decided by chance and teach the fit little.
RIGS = [(0.15, 100, 0.02), (1.0, 100, 0.02), (2.0, 100, 0.02), (0.5, 200, -0.03), (1.5, 200, -0.03)]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="actubench demo", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", default="actubench-demo")
    ap.add_argument("--fast", action="store_true", help="test on three conditions instead of seven")
    ap.add_argument("--strict", action="store_true", help="fail if a value ends up over 15%% off (for automatic tests)")
    ap.add_argument("--jobs", type=int, default=None)
    a = ap.parse_args(argv)
    root = os.path.abspath(a.folder)
    marker = os.path.join(root, ".actubench-demo")
    if os.path.isdir(root) and os.listdir(root) and not os.path.exists(marker):
        raise SystemExit(f"{root} has other files in it: pick an empty --folder")
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(os.path.join(root, "configs"))
    open(marker, "w").close()
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [PKG_ROOT, os.environ.get("PYTHONPATH")])))

    def step(text, command):
        print(f"\n--- {text}\n$ actubench {command}", flush=True)
        if subprocess.run([sys.executable, "-m", "actubench", *shlex.split(command)], cwd=root, env=env).returncode:
            raise SystemExit("the demo stopped here")

    guess, limit = 0.034, 20.0
    step("Describe the motor. The inertia is a guess, 40% off on purpose",
         f"new demo --peak-torque {limit:g} --rated-torque 8 --inertia {guess}")
    step("Pick weights, and get gains that suit them", "plan --motor demo --masses 0.15 1 2 --lengths 0.1 0.2")
    for i, (m, mm, zero) in enumerate(RIGS):
        L, tip = mm / 1000, float(f"{0.5 * m * 0.04 ** 2:.2g}")
        J = inertia(guess, m, 0.02, L, tip)
        kd = suggest_kd(J)
        kps = usable_kps((m + 0.01) * G * L, J, kd, limit)
        kps = [kps[0], kps[2], kps[-1]]
        bench = (f"--mass {m} --arm-mass 0.02 --length {L} --tip-inertia {tip} "
                 f"--driver-arg zero={zero} --driver-arg seed={i}")
        if m >= 1:
            step(f"Slow sweep with {m} kg, for the torque scale", f"record --sweep --motor demo --driver simulated {bench} --kd 1")
        step(f"The four motions with {m} kg on the {mm} mm arm",
             f"record --motor demo --driver simulated {bench} --zero {zero} --kd {kd} --kps " + " ".join(str(k) for k in kps))
    step("Work out the torque scale", "scale --motor demo --write")
    step("Check the recordings", "check --motor demo --mark-close-drops")
    step("Choose and fit the model", "identify --motor demo --quick"
         + (" --holdouts config:0.15@0.1 config:1@0.1 config:1.5@0.2" if a.fast else "")
         + (f" --jobs {a.jobs}" if a.jobs else ""))

    with open(os.path.join(root, "models", "demo.json")) as f:
        v = json.load(f)["values"]
    r = [x for k, x in v.items() if k.startswith("r[")][0]
    # Friction depends on the load, so compare it at 1 kg on the 100 mm arm.
    t_load = TRUE["k_radial"] * G
    f_load = v["k_r"] * G + (v["k_g"] + v["k_m"]) * 0.7 * G * 0.1
    rows = [("rotor inertia, kg.m2", TRUE["armature"], v["armature"]),
            ("torque scale", TRUE["torque_scale"], r),
            ("sliding friction at 1 kg, N.m", TRUE["Fc"] + t_load, v["Fc"] + f_load),
            ("breakaway friction at 1 kg, N.m", TRUE["Fs"] + t_load, v["Fc"] + v["dFs"] + f_load),
            ("viscous friction, N.m.s/rad", TRUE["b"], v["b"])]
    print(f"\n{'':34s}{'true':>8s}{'found':>8s}")
    for name, t, x in rows:
        print(f"{name:34s}{t:8.3f}{x:8.3f}")
    off = [name for name, t, x in rows if abs(x / t - 1) > 0.15]
    if off and a.strict:
        raise SystemExit(f"more than 15% off: {', '.join(off)}")
    print(f"\nEverything is in {root}. Read out/demo/identify/report.md, then docs/your-actuator.md for your own motor.")
    return rows


if __name__ == "__main__":
    main()
