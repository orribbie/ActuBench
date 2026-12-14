"""The stand-alone Actuator class integrates to the same trajectory as the fitting simulator.

    python tests/test_actuator.py
"""
import os

import numpy as np

import _common  # noqa: F401  (sys.path)
from _common import PKG_ROOT, Checker

from actubench.actuator import Actuator
from actubench.config import load_config
from actubench.data import load_logs
from actubench.evaluate import simulate_params
from actubench.model import load_params

G = 9.80665


def main():
    ck = Checker("test_actuator")
    for motor, name in (("rs03", "sin_sin_kp15_m0.927"), ("rs06", "2026-09-24_190202"),
                        ("el05", "sin_sin_kp15_m0.244"), ("el05", "lift_and_drop_kp25_m0.584"),
                        ("rs06", "up_and_down_kp170_m2.29_l0.2")):
        cfg, path = load_config(motor), os.path.join(PKG_ROOT, "models", f"{motor}.json")
        log = next(l for l in load_logs(cfg) if name in l.name)
        doc = load_params(path)
        doc["values"]["delay"] = 0.0                       # the class leaves delay to the caller
        ref = simulate_params(cfg, doc, [log])[0][:, 0]

        act, h = Actuator.load(path, log.session), cfg["dt"] / 2
        m, a, L = log.mass, log.arm_mass, log.length
        J = act.armature + (m + a / 3) * L ** 2 + log.header["tip_inertia"]
        delta = doc["values"][f"delta[{log.mount}]"]
        q, dq, out = log.q[0], log.dq[0], []
        for k in range(len(log.t)):
            out.append(q)
            for sub in range(2):
                goal, on = log.goal[k], bool(log.te[k])
                if sub and not doc["flags"]["zoh"]:         # without zoh, commands are blended
                    n = min(k + 1, len(log.t) - 1)
                    goal, on = (goal + log.goal[n]) / 2, on or bool(log.te[n])
                tau_m = act.motor_torque(q, dq, goal, log.header["kp"], log.header["kd"]) if on else 0.0
                tau_g = (m + a / 2) * G * L * np.sin(q + delta)
                F = act.friction_limit(dq, tau_m, tau_g, (m + a) * G)
                dq = float(act.step_velocity(dq, tau_m - tau_g, J, h, F))
                q += dq * h
        d = np.degrees(np.abs(np.array(out) - ref).max())
        err = np.degrees(np.abs(ref - log.q).mean())
        ck.check(f"{log.name}", d < 1e-6, f"max difference {d:.1e} deg (model vs bench {err:.2f} deg)")
    ck.finish()


if __name__ == "__main__":
    main()
