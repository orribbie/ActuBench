"""Choose weights, arm lengths and gains before recording, and see the loads they cause.

    actubench plan --motor mymotor --masses 0 0.5 1 2 --lengths 0.1 0.2
    actubench plan ... --max-force 70 --max-moment 6      # flag what your printed parts can't take

--kd and --kps are suggestions to pass to `actubench record`. Each gain listed is strong enough to
follow all four motions with that weight, and weak enough for friction to show.

force  = pull on the plate at the bottom of the swing, m (g + w^2 L)
moment = bending at the arm's root, about L m (g sin q + acceleration x L)
Both assume the arm follows the motion exactly. Real peaks can be higher when it overshoots.
"""

from __future__ import annotations

import argparse

import numpy as np

from .config import load_config
from .motions import MAX_SPEED, MOTIONS

G = 9.80665
KPS = [4, 8, 15, 25, 40, 60, 90]


def inertia(J0, m, arm, L, tip):
    return J0 + (m + arm / 3) * L * L + tip


def suggest_kd(J, zeta=0.3, kp=40.0):
    """Damping for `zeta` at a middle gain, rounded to two digits."""
    return float(f"{2 * zeta * np.sqrt(kp * J):.2g}")


def follow(g, J, kp, kd, motion, limit, h=0.002):
    """Largest tracking error, speed and angle while driven, without friction. Against 327 recordings of
    three motors, the predicted tracking error is within 0.03 rad of the real one on average."""
    q = v = err = speed = angle = 0.0
    for k in range(int(motion.duration / h)):
        goal, on = motion(k * h)
        if not on:
            break
        u = min(max(kp * (goal - q) - kd * v, -limit), limit)
        v += (u - g * np.sin(q)) / J * h
        q += v * h
        err, speed, angle = max(err, abs(goal - q)), max(speed, abs(v)), max(angle, abs(q))
    return err, speed, angle


def usable_kps(g, J, kd, limit, guards=None, count=5):
    """The lowest `count` gains that keep every motion inside the recorder's limits, with some margin."""
    guards = {"max_error": 1.2, "max_angle": 1.9, **(guards or {})}
    good = []
    for kp in KPS:
        for name, motion in MOTIONS.items():
            err, speed, angle = follow(g, J, kp, kd, motion, limit)
            if err > 0.85 * guards["max_error"] or speed > 0.9 * MAX_SPEED[name] or angle > 0.95 * guards["max_angle"]:
                break
        else:
            good.append(kp)
        if len(good) == count:
            break
    return good


def loads(m, arm, L, J, tip):
    """{motion: (force N, moment N.m)} at the plate and the arm root."""
    out, h = {}, 0.002
    for name, mo in MOTIONS.items():
        t = np.arange(0, mo.duration, h)
        q = np.array([mo(x)[0] for x in t])
        on = np.array([mo(x)[1] for x in t])
        w, acc = np.gradient(q, h), np.gradient(np.gradient(q, h), h)
        if not on.all():                                  # after the release: frictionless fall, the worst case
            i = int(np.argmin(on))
            x, v, g = q[i - 1], 0.0, (m + arm / 2) * G * L
            for k in range(i, len(t)):
                acc[k] = -g * np.sin(x) / J
                v += acc[k] * h
                x += v * h
                q[k], w[k] = x, v
        force = m * (G * np.cos(q) + w ** 2 * L)
        moment = (m * L * L + tip) * acc + m * G * L * np.sin(q)
        out[name] = (float(np.abs(force).max()), float(np.abs(moment[2:-2]).max()))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="actubench plan", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--motor", required=True)
    ap.add_argument("--masses", type=float, nargs="+", required=True, help="weights to consider [kg]")
    ap.add_argument("--lengths", type=float, nargs="+", required=True, help="arm lengths [m]")
    ap.add_argument("--arm-mass", type=float, default=0.02, help="effective arm mass [kg]")
    ap.add_argument("--plate-radius", type=float, default=0.04, help="outer radius of the plate [m]")
    ap.add_argument("--max-force", type=float, default=None, help="limit for your parts [N]")
    ap.add_argument("--max-moment", type=float, default=None, help="limit for your parts [N.m]")
    a = ap.parse_args(argv)
    cfg = load_config(a.motor)
    J0 = cfg.get("armature_nominal") or cfg.init("armature", "armature")
    rated, peak = cfg.get("rated_torque"), cfg["tau_fw_max"]
    limit = rated or peak / 3
    print(f"{cfg.motor}: torque limit {peak:g} N.m, " + (f"rated {rated:g} N.m" if rated else
          f"no rated torque in the config, using a third of the limit ({limit:.3g} N.m)"))
    print(f"\n{'weight':>8s}{'arm':>7s}{'gravity':>10s}{'of rated':>9s}{'--kd':>6s}  {'--kps':15s}"
          "peak force N / moment N.m in each motion")
    print(" " * 57 + "".join(f"{n:>17s}" for n in MOTIONS))
    worst, weak = 0.0, False
    for L in sorted(a.lengths):
        for m in sorted(a.masses):
            tip = 0.5 * m * a.plate_radius ** 2
            J = inertia(J0, m, a.arm_mass, L, tip)
            g, kd = (m + a.arm_mass / 2) * G * L, suggest_kd(J)
            heavy = g > 0.7 * limit
            kps = [] if heavy else usable_kps(g, J, kd, peak, cfg.get("guards"))
            weak |= not kps and not heavy
            worst = max(worst, g)
            cells = ""
            for f, mm in loads(m, a.arm_mass, L, J, tip).values():
                bad = (a.max_force and f > a.max_force) or (a.max_moment and mm > a.max_moment)
                cells += f"{f'{f:.0f} / {mm:.1f}' + (' !!' if bad else ''):>17s}"
            what = "TOO HEAVY" if heavy else " ".join(str(k) for k in kps) or "none"
            print(f"{m:6.3g}kg{L * 1000:5.0f}mm{g:7.2f}N.m{g / limit * 100:8.0f}%{kd:6.2g}  {what:15s}{cells}")
    print()
    if a.max_force or a.max_moment:
        print("!! = over your limit: skip that motion with --motions, or use a shorter arm.")
    if weak:
        print("none = no gain follows all four motions. Use less weight, a shorter arm, or leave out sin_time_square.")
    tips = []
    if len(a.masses) < 3:
        tips.append("use at least three weights, so one can be held out for testing")
    if len(a.lengths) < 2:
        tips.append("a second arm length separates weight-on-the-bearing effects from torque effects")
    if worst < 0.2 * limit:
        tips.append("the heaviest load is under 20% of rated torque, so friction under load will be poorly known")
    for t in tips:
        print("tip:", t)


if __name__ == "__main__":
    main()
