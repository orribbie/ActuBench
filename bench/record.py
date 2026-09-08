# Record one pendulum trajectory on a Robstride / EduLite motor.
#
#   cd bench && python record.py --model rs03 --id 1 --mass 0.5 --arm-mass 0.05 --length 0.15 \
#       --kp 8 --kd 0.3 --trajectory sin_time_square --logdir ../data/rs03
#
# Read docs/bench.md first. THIS MOVES A LOADED ARM, AND AN ABORT CUTS TORQUE SO THE LOAD FALLS.
#
# SAFETY:
#  * motor bolted down; pendulum has clear ±90° swing; nobody in the arc
#  * set the mechanical zero so q=0 is the arm hanging straight DOWN
#    (gravity torque = m·g·L·sin(q)); zero_pendulum.py does this
#  * lift_and_drop disables torque and lets the arm FALL: regen goes into the
#    bus -> battery or regen-tolerant PSU only
#  * set a PSU current limit suited to the motor
#
# "torque disable" is implemented as a zero-gain MIT frame (kp=kd=tau=0) so
# the drive stays enabled but commands zero quadrature current. This is not
# identical to a true power-stage disable but is the safe equivalent on this
# firmware; it is logged as torque_enable=false.

import argparse
import datetime
import json
import os
import time

import numpy as np

from trajectory import trajectories

from charlab.bus import open_bus
from charlab.motor import RobstrideMotor

DT = 0.004  # 250 Hz command/log rate (SocketCAN RTT ~0.5 ms leaves margin)

parser = argparse.ArgumentParser()
parser.add_argument("--model", type=str, required=True, choices=["rs03", "rs06", "el05"])
parser.add_argument("--id", type=int, default=1)
parser.add_argument("--iface", type=str, default="socketcan")
parser.add_argument("--channel", type=str, default="can0")
parser.add_argument("--mass", type=float, required=True, help="tip mass [kg]")
parser.add_argument("--arm-mass", type=float, required=True, help="arm mass [kg]")
parser.add_argument("--length", type=float, required=True, help="arm length [m]")
parser.add_argument("--tip-inertia", type=float, default=0.0,
                    help="tip load's OWN inertia about the swing axis [kg.m^2], "
                         "Jcm = 0.5*m*(Ro^2+Ri^2) for a disc. A 6 in, 5 lb plate = 0.0068. "
                         "Ignoring it biases the fitted armature differently in every row.")
parser.add_argument("--kp", type=float, required=True, help="MIT-mode kp [N.m/rad]")
parser.add_argument("--kd", type=float, default=0.3, help="MIT-mode kd [N.m.s/rad]")
parser.add_argument("--vin", type=float, default=48.0)
parser.add_argument("--trajectory", type=str, default="sin_time_square")
parser.add_argument("--logdir", type=str, required=True)
parser.add_argument("--temp-max", type=float, default=70.0)
args = parser.parse_args()

if args.trajectory not in trajectories:
    raise ValueError(f"Unknown trajectory: {args.trajectory} (have {list(trajectories)})")
trajectory = trajectories[args.trajectory]
if args.kd <= 0.0 and args.trajectory in ("sin_sin", "sin_time_square"):
    raise SystemExit("refusing kd=0 with a fast trajectory: undamped resonance flipped the pendulum on 2026-09-05; use kd >= 0.1")

# Per-trajectory speed ceiling. A single 12 rad/s guard was a FALSE POSITIVE: sin_time_square
# is sin(t^2), so its *commanded* velocity is 2t*cos(t^2) and reaches 11.8 rad/s at t=5.9 s by
# construction (aborted kp=8 on 2026-09-07). Ceilings are set above each trajectory's own design
# peak but far below the 50 rad/s reached by the 2026-09-05 kd=0 flip, so a real runaway still
# trips. Slow trajectories keep a TIGHTER guard than the old blanket value.
VMAX_GUARD = {
    # 25, not 20: at kp=40 with the heavier stacks the closed loop is only lightly damped
    # (kd is fixed at 0.3, so zeta = kd/(2*sqrt(kp*J)) falls to 0.22 at 0.584 kg and 0.19 at
    # 1.151 kg) and the tail of sin(t^2) drives a genuine velocity overshoot to ~21 rad/s --
    # 1.6x the 10-13.4 rad/s seen in every other kp/load cell. That overshoot is real
    # closed-loop behaviour the fit should see. 25 rad/s is 56 % of the EL05's 45 rad/s
    # no-load speed and half the 50 rad/s reached by the 2026-09-05 kd=0 flip; the real
    # protection against going over the top is the +/-1.9 rad position guard below.
    "sin_time_square": 25.0,  # commanded peak 2*duration = 12 rad/s
    "lift_and_drop":   15.0,  # free fall from -90 deg; ~10.6 rad/s at the heaviest EL05 stack
    "sin_sin":         12.0,  # commanded peak ~5 rad/s
    "up_and_down":      6.0,  # commanded peak ~1.2 rad/s
}
# never guard above where the velocity field itself saturates (RS03 decodes only +/-20 rad/s)
from charlab.models import MODELS
VMAX = min(VMAX_GUARD.get(args.trajectory, 12.0), 0.9 * MODELS[args.model].scaling.v_max)

os.makedirs(args.logdir, exist_ok=True)

bus = open_bus(args.iface, args.channel)
motor = RobstrideMotor(bus, args.id, args.model)

# ---- preflight ------------------------------------------------------------
motor.ping()
q_raw = motor.read_param("mechPos")
# mechPos is MULTI-TURN and can come back on a different 2*pi branch: the RS03 read -6.213 rad
# on 2026-09-07 while the arm sat physically 0.07 rad from its stored zero. Two consequences if
# that is not handled: the gate below rejects a perfectly good rig, and -- far worse -- commanding
# position 0 from there would drive the arm a FULL REVOLUTION. So work in the nearest branch:
# every command is offset by TURN_OFFSET and every logged position is shifted back, leaving the
# log in the physical frame the fitter expects.
TURN_OFFSET = 2 * np.pi * round(q_raw / (2 * np.pi))
q0 = q_raw - TURN_OFFSET
print(f"[preflight] mechPos = {q_raw:+.3f} rad"
      + (f"  -> branch offset {TURN_OFFSET:+.3f}, physical {q0:+.3f} rad" if TURN_OFFSET else ""))
# A BARE ARM DOES NOT RETURN TO THE BOTTOM between runs: its gravity torque (0.005 N.m at L75)
# is an order of magnitude below Coulomb friction (0.044 N.m), so it parks wherever the previous
# trajectory ended -- sin_time_square finishes at sin(36 rad) = -0.99, up_and_down at +1.26.
# The old 1.0 rad gate rejected that as a lost zero (hit 2026-09-07 on the arm-only config).
# Legitimate parking positions reach ~1.6 rad, so gate at 2.0; a genuinely lost zero is far worse.
if abs(q0) > 2.0:
    raise SystemExit(f"Zero is off ({q0:+.2f} rad): put the arm straight down and set_zero() first.")
motor.enable()

# Return to 0 with a position RAMP, never a step. Stepping the setpoint from -1.25 rad at kp=40
# commands 50 N.m instantly and slams the arm through the bottom; this was harmless only while
# every run happened to start near zero. Ramping the setpoint keeps the tracking error, and so
# the torque, at the level the trajectory itself uses.
HOME_SPEED = 0.6  # rad/s
n_home = int(abs(q0) / HOME_SPEED / DT)
if n_home:
    print(f"[home] ramping {q0:+.3f} -> 0 over {n_home * DT:.1f} s at {HOME_SPEED} rad/s")
    for i in range(n_home):
        motor.op_command(pos=q0 * (1.0 - (i + 1) / n_home) + TURN_OFFSET, vel=0.0,
                         kp=args.kp, kd=args.kd, tau_ff=0.0)
        time.sleep(DT)

# settle at 0 for 1 s so every log starts identically. Use the BLOCKING command so
# every feedback frame is consumed: with op_command_nowait the replies pile up in the
# adapter's RX buffer and are then logged one per tick during the trajectory, which
# shows up as a ~1 s fake lag (seen 2026-09-05 on the first EL05 smoke test).
t0 = time.monotonic()
while time.monotonic() - t0 < 1.0:
    motor.op_command(pos=TURN_OFFSET, vel=0.0, kp=args.kp, kd=args.kd, tau_ff=0.0)
    time.sleep(DT)
motor.drain(100000)   # discard anything still queued so sample 0 is fresh

# ---- record ---------------------------------------------------------------
data = {
    "mass": args.mass,
    "arm_mass": args.arm_mass,
    "length": args.length,
    "tip_inertia": args.tip_inertia,
    "kp": args.kp,
    "kd": args.kd,
    "vin": args.vin,
    "motor": args.model,
    "trajectory": args.trajectory,
    "entries": [],
}

start = time.monotonic()
next_tick = start
abort_reason = None
try:
    while True:
        t = time.monotonic() - start
        if t > trajectory.duration:
            break

        goal_position, torque_enable = trajectory(t)
        if torque_enable:
            fb, _, _ = motor.op_command(
                pos=goal_position + TURN_OFFSET, vel=0.0, kp=args.kp, kd=args.kd, tau_ff=0.0
            )
        else:
            fb, _, _ = motor.op_command(pos=TURN_OFFSET, vel=0.0, kp=0.0, kd=0.0, tau_ff=0.0)

        if fb is not None:
            fb.pos -= TURN_OFFSET     # back to the physical frame for guards AND for the log
            # ---- runtime safety guards (added 2026-09-05 after a kd=0 sin_sin run flipped the
            # pendulum over the top and hit the 50 rad/s / 6 N.m limits): abort on any of
            # tracking error > 1.2 rad, |speed| > 12 rad/s, |q| > 1.9 rad (never above horizontal+20deg)
            if torque_enable and abs(goal_position - fb.pos) > 1.2:
                raise SystemExit(f"ABORT: tracking error {abs(goal_position-fb.pos):.2f} rad > 1.2 at t={t:.2f}s")
            if abs(fb.vel) > VMAX:
                raise SystemExit(f"ABORT: speed {fb.vel:.1f} rad/s > {VMAX:g} at t={t:.2f}s")
            if abs(fb.pos) > 1.9:
                raise SystemExit(f"ABORT: position {fb.pos:.2f} rad beyond +/-1.9 (over the top) at t={t:.2f}s")
            data["entries"].append(
                {
                    "timestamp": t,
                    "position": fb.pos,
                    "speed": fb.vel,
                    "load": fb.tau,
                    "input_volts": args.vin,
                    "goal_position": goal_position,
                    "torque_enable": bool(torque_enable),
                }
            )
            if fb.temp > args.temp_max:
                raise SystemExit(f"ABORT: motor temp {fb.temp:.1f} C > {args.temp_max}")

        next_tick += DT
        sleep = next_tick - time.monotonic()
        if sleep > 0:
            time.sleep(sleep)

    # PARK before releasing. motor.stop() cuts torque wherever the trajectory ended, and the arm
    # then COASTS: deceleration is friction/J, which for the unloaded RS06 is only 12.8 rad/s^2,
    # so from 10 rad/s it freewheels 3.9 rad (the RS03 would do 16). That is how the arm-only
    # rs06 row reached -2.18 rad and tripped the next run's preflight gate (2026-09-08), and very
    # likely how the rs03 ended up a full turn out earlier. A weighted arm hides this because
    # gravity pulls it back; a bare one does not. Ramping the setpoint home first costs 2 s.
    fb_last, _, _ = motor.op_command(pos=TURN_OFFSET, vel=0.0, kp=0.0, kd=0.0, tau_ff=0.0)
    q_end = (fb_last.pos - TURN_OFFSET) if fb_last is not None else 0.0
    n_park = int(abs(q_end) / HOME_SPEED / DT)
    if n_park:
        print(f"[park] ramping {q_end:+.3f} -> 0 before release")
        for i in range(n_park):
            motor.op_command(pos=q_end * (1.0 - (i + 1) / n_park) + TURN_OFFSET, vel=0.0,
                             kp=args.kp, kd=args.kd, tau_ff=0.0)
            time.sleep(DT)
except SystemExit as _e:
    abort_reason = str(_e)
finally:
    motor.stop()

# ---- save -----------------------------------------------------------------
stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
if abort_reason:
    # Keep the partial trace. A guard abort used to discard everything, so "was that a real
    # excursion or a one-sample velocity glitch?" could only be answered from NEIGHBOURING runs
    # (the 2026-09-07 kp=40 abort). It goes in an aborted/ subdirectory, which the
    # data loader does not read, so it can never reach the fitter.
    adir = f"{args.logdir}/aborted"
    os.makedirs(adir, exist_ok=True)
    data["abort_reason"] = abort_reason
    afile = (f"{adir}/{stamp}_{args.model}_{args.trajectory}_kp{args.kp:g}"
             f"_m{args.mass:g}_l{args.length:g}.json")
    with open(afile, "w") as f:
        json.dump(data, f)
    print(f"partial trace ({len(data['entries'])} entries) saved to {afile}")
    raise SystemExit(abort_reason)
fname = f"{args.logdir}/{stamp}_{args.model}_{args.trajectory}_kp{args.kp:g}_m{args.mass:g}_l{args.length:g}.json"
with open(fname, "w") as f:
    json.dump(data, f)
n = len(data["entries"])
import numpy as _np
err = _np.degrees(_np.abs(_np.array([e["goal_position"] - e["position"] for e in data["entries"] if e["torque_enable"]])))
print(f"saved {fname} ({n} entries, {n / max(t, 1e-9):.0f} Hz effective; tracking error while driven: rms {_np.sqrt((err**2).mean()):.2f} deg, max {err.max():.2f} deg)")
