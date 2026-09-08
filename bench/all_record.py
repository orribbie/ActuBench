# Sweep the four identification trajectories over a set of kp values for one mass/length
# combination, pausing between runs:
#
#   cd bench && python all_record.py --model rs06 --id 1 --mass 0.927 --arm-mass 0.0184 \
#       --length 0.10 --tip-inertia 0.00074 --kd 0.62 --logdir ../data/rs06
#
# Repeat per mass/length combination. Use at least two arm lengths (see docs/methodology.md).

import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))

# Low to moderate gains, where friction and inertia are visible in the motion.
DEFAULT_KPS = {
    "rs03": [4, 8, 15, 25, 40],
    "rs06": [4, 8, 15, 25, 40],
    "el05": [4, 8, 15, 25, 40],   # neck EL05s deploy at kp 40 -> bracket it
}
TRAJECTORIES = ["sin_time_square", "lift_and_drop", "up_and_down", "sin_sin"]

parser = argparse.ArgumentParser()
parser.add_argument("--model", type=str, required=True, choices=list(DEFAULT_KPS))
parser.add_argument("--id", type=int, default=1)
parser.add_argument("--iface", type=str, default="socketcan")
parser.add_argument("--channel", type=str, default="can0")
parser.add_argument("--mass", type=float, required=True)
parser.add_argument("--arm-mass", type=float, required=True)
parser.add_argument("--length", type=float, required=True)
parser.add_argument("--tip-inertia", type=float, default=0.0)
parser.add_argument("--kd", type=float, default=0.3)
parser.add_argument("--vin", type=float, default=48.0)
parser.add_argument("--logdir", type=str, required=True)
parser.add_argument("--kps", type=float, nargs="*", default=None)
# Deploy-regime rows need the SLOW trajectories only. Our MIT frames send vel=0, so kd is pure
# damping: at kd=14.9 on an RS03 the damping term alone reaches the 60 N.m effort
# limit at 4 rad/s, while sin_time_square commands 11.8. Running it there measures saturation,
# not the plant.
parser.add_argument("--trajectories", type=str, nargs="*", default=None,
                    choices=TRAJECTORIES, help=f"subset of {TRAJECTORIES}")
parser.add_argument("--pause", type=float, default=10.0, help="seconds between runs")
args = parser.parse_args()

kps = args.kps if args.kps else DEFAULT_KPS[args.model]

for kp in kps:
    for traj in (args.trajectories or TRAJECTORIES):
        print(f"\n=== {args.model} kp={kp} {traj} (m={args.mass} l={args.length}) ===")
        cmd = [
            # -u: the child writes into the runner's pipe, where Python would otherwise block-
            # buffer ~4-8 KB and only flush at exit, so [preflight]/[home] appeared long after
            # the motor had already moved. Unbuffered keeps the terminal live with the bench.
            sys.executable, "-u", os.path.join(HERE, "record.py"),
            "--model", args.model, "--id", str(args.id),
            "--iface", args.iface, "--channel", args.channel,
            "--mass", str(args.mass), "--arm-mass", str(args.arm_mass),
            "--length", str(args.length),
            "--tip-inertia", str(args.tip_inertia),
            "--kp", str(kp), "--kd", str(args.kd),
            "--vin", str(args.vin),
            "--trajectory", traj, "--logdir", args.logdir,
        ]
        r = subprocess.run(cmd)
        if r.returncode != 0:
            raise SystemExit(f"record failed (kp={kp}, {traj}) — stopping sweep")
        time.sleep(args.pause)

print("\nSweep complete. Next: python -m actubench.fit (see docs/adding-data.md)")
