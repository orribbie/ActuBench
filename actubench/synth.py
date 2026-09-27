"""Synthetic logs: hand-built releases for the stick/slip tests, and model-generated copies of real
logs (real headers + real goal/torque_enable, simulated q) for the parameter-recovery test.
"""

from __future__ import annotations

import copy

import numpy as np

from . import sim
from .data import Batch, Log
from .model import ParamSpace


def make_log(name: str, *, mass: float, length: float, arm_mass: float = 0.0,
             tip_inertia: float = 0.0, kp: float = 0.0, kd: float = 0.0, T: int = 500,
             dt: float = 0.004, q0: float = 0.0, dq0: float = 0.0, goal=None, te=None,
             session: str = "synthetic", mount: str = "synthetic_mount",
             trajectory: str = "lift_and_drop") -> Log:
    """A Log with given geometry. Default: torque disabled for the whole log (free release from
    q0 at velocity dq0)."""
    t = np.arange(T) * dt
    goal = np.zeros(T) if goal is None else np.asarray(goal, dtype=float)
    te = np.zeros(T, dtype=bool) if te is None else np.asarray(te, dtype=bool)
    q = np.full(T, q0)
    dq = np.zeros(T)
    dq[0] = dq0
    header = dict(mass=mass, arm_mass=arm_mass, length=length, tip_inertia=tip_inertia, kp=kp,
                  kd=kd, vin=0.0, motor="synthetic", trajectory=trajectory)
    return Log(name=name, path="", stamp=name, date="synthetic", header=header, t=t, q=q, dq=dq,
               goal=goal, te=te, load=np.zeros(T), session=session, mount=mount)


def simulate_values(space: ParamSpace, logs, values: dict, dt: float, record_dq: bool = False):
    """Roll out one parameter set on logs -> (q (T,N), dq (T,N) or None, mae (N,))."""
    batch = Batch(logs, dt)
    pp = ParamSpace.physical(space.population_from_values(values, 1), space.bind(logs))
    mae, rec = sim.rollout(batch, pp, space.flags, space.tau_max, record=True,
                           record_dq=record_dq)
    dq = rec["dq"][:, 0, :] if record_dq else None
    return rec["q"][:, 0, :], dq, mae[0]


def synthetic_copies(space: ParamSpace, logs, values: dict, dt: float,
                     noise_deg: float = 0.0, seed: int = 0):
    """Copies of real logs whose measured q/dq are replaced by the model's trajectory under
    `values` (optionally plus white encoder noise). Headers, goal and torque_enable are real."""
    q, dq, _ = simulate_values(space, logs, values, dt, record_dq=True)
    rng = np.random.default_rng(seed)
    out = []
    for j, l in enumerate(logs):
        n = len(l.t)
        c = copy.copy(l)
        c.q = q[:n, j] + (np.radians(noise_deg) * rng.standard_normal(n) if noise_deg else 0.0)
        c.dq = dq[:n, j].copy()
        c.dq[0] = l.dq[0]                       # the simulator starts from the log's dq[0]
        c.q[0] = l.q[0]
        c.name = l.name + "_synthetic"
        out.append(c)
    return out
