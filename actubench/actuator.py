"""A fitted motor as a small object you can drop into your own simulator (numpy only).

    from actubench.actuator import Actuator
    rs06 = Actuator.load("models/rs06.json")

    tau_m = rs06.motor_torque(q, dq, q_goal, kp, kd)          # what the drive really produces
    F     = rs06.friction_limit(dq, tau_m, tau_gravity, W)    # most friction can resist right now
    dq    = rs06.step_velocity(dq, tau_net, J, h, F)          # stick or slip, one time step

J is the total inertia at the joint and must include `rs06.armature`. Friction here is a limit, not
a force: it can hold or stop the joint but never push it backwards.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import load_params


@dataclass
class Actuator:
    motor: str
    armature: float         # reflected rotor inertia at the output [kg.m^2]
    torque_scale: float     # true N.m per N.m the drive thinks it commands
    tau_limit: float        # drive's own torque clamp, in the drive's units
    delay: float            # command delay [s]
    Fc: float               # sliding friction [N.m]
    Fs: float               # breakaway friction [N.m]
    vs: float               # speed over which breakaway fades to sliding [rad/s]
    b: float                # viscous friction [N.m.s/rad]
    k_gravity: float        # extra friction per N.m of gravity torque
    k_radial: float         # extra friction per N of radial load [N.m/N]
    k_motor: float          # extra friction per N.m of motor torque

    @classmethod
    def load(cls, path: str, session: str | None = None) -> "Actuator":
        """Read a params file. `session` picks the torque scale (default: the latest one)."""
        doc = load_params(path)
        v = doc["values"]
        scales = {k: x for k, x in v.items() if k == "r" or k.startswith("r[")}
        r = scales[f"r[{session}]"] if session else scales[sorted(scales)[-1]]
        return cls(doc["motor"], v["armature"], r, doc["tau_fw_max"], v["delay"], v["Fc"],
                   v["Fc"] + v["dFs"], v["vs"], v["b"], v["k_g"], v["k_r"], v["k_m"])

    def motor_torque(self, q, dq, q_goal, kp, kd):
        """Output torque of the drive's MIT-mode PD (zero velocity setpoint, no feed-forward)."""
        return self.torque_scale * np.clip(kp * (q_goal - q) - kd * dq, -self.tau_limit, self.tau_limit)

    def friction_limit(self, dq, tau_motor=0.0, tau_gravity=0.0, radial_load=0.0):
        load = (self.k_gravity * np.abs(tau_gravity) + self.k_radial * np.abs(radial_load)
                + self.k_motor * np.abs(tau_motor))
        v = np.abs(dq)
        return self.Fc + load + self.b * v + (self.Fs - self.Fc) * np.exp(-(v / self.vs) ** 2)

    @staticmethod
    def step_velocity(dq, tau_net, J, h, F):
        """New velocity after a step h under tau_net (motor + gravity + contact, no friction)."""
        tau_stop = J * dq / h + tau_net
        slip = dq + (tau_net - np.sign(tau_stop) * F) * h / J
        return np.where(np.abs(tau_stop) <= F, 0.0, slip)
