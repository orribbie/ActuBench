"""Batched pendulum simulator for the actubench model (population P x logs N x time).

State (per member p, log n): q (encoder frame, rad), dq (rad/s). Physical angle = q + delta.

Per sub-step of length h = dt / substeps (see docs/model.md for the equations):

    goal_d, en_d  = goal / torque_enable at time t - delay. With flag zoh each 4 ms command is
                    held until the next one; without it they are blended linearly
    u      = clip(kp (goal_d - q) - kd dq, -tau_fw_max, +tau_fw_max)     firmware MIT PD, v_ref=0
    tau_m  = r * u * en_d                                                 kd-scaled law
    tau_g  = G sin(q + delta),  G = (m s + arm/2) g L                     gravity (restoring)
    net    = tau_m - tau_g
    Lload  = k_g |tau_g| + k_r (m+arm) g + k_m |tau_m|                    load-dependent friction
    F      = Fc + Lload + b|dq| + (dFs + c_ls Lload) exp(-(|dq|/vs)^alpha)   friction budget
             (times foff while torque is off, with flag off_scale)
    tau_stop = (J/h) dq + net                                              torque that stops the
                                                                          joint within this step
    if |tau_stop| <= F : dq = 0                     (stick: friction holds / stops the motion)
    else               : dq += (net - sign(tau_stop) F) h / J             (slip)
    q += dq h                                        (semi-implicit Euler)

At dq = 0 the budget equals the static level Fs + (1 + c_ls) Lload (exp(0) = 1), so a joint at
rest stays stuck until |net| exceeds it; while sliding the budget falls toward the Coulomb level
Fc + Lload. Friction never exceeds the stopping torque, so it can never reverse the motion or add
energy. With stribeck=load=False, substeps=1 this is exactly BAM's Simulator.step for model m1
with the rs03kd control law (tests/test_baseline.py).
"""

from __future__ import annotations

import numpy as np

G_ACC = 9.80665


def rollout(batch, pp: dict, flags: dict, tau_max: float, w: np.ndarray | None = None,
            record: bool = False, record_dq: bool = False, dq_clip: float = 100.0):
    """Simulate a population on a batch.

    :param batch: data.Batch (T, N arrays).
    :param pp: ParamSpace.physical() output: globals (P,1), delta/r/s (P,N), W (1,N).
    :param flags: variant flags (uses stribeck, load, load_static, alpha_free, substeps).
    :param tau_max: firmware torque clip (firmware units).
    :param w: (T,N) per-frame MAE weights (default batch.weights()).
    :param record: also return the simulated trajectory.
    :param record_dq: with record, also keep the velocity trajectory.
    :returns: (mae_deg (P,N), rec) with rec = None or {"q": (T,P,N)[, "dq": (T,P,N)]}
    """
    T, N = batch.T, batch.N
    P = pp["armature"].shape[0]
    S = int(flags.get("substeps", 1))
    dt = batch.dt
    h = dt / S
    use_stribeck = bool(flags.get("stribeck", False))
    use_load = bool(flags.get("load", False))
    use_ls = use_load and bool(flags.get("load_static", False))
    alpha_free = bool(flags.get("alpha_free", False))
    zoh = bool(flags.get("zoh", False))
    off_scale = bool(flags.get("off_scale", False))
    foff = pp["foff"] if "foff" in pp else 1.0

    if w is None:
        w = batch.weights()
    wsum = w.sum(axis=0)                                            # (N,)

    # --- geometry and inertia (constant per member/log) ------------------------------------
    m, arm, L, tip = batch.mass, batch.arm, batch.L, batch.tip
    s = pp["s"]
    G = (m * s + 0.5 * arm) * G_ACC * L                             # (P,N) gravity amplitude
    J = pp["armature"] + (m * s * s + arm / 3.0) * L * L + tip      # (P,N) total inertia
    Jh = J / h
    hJ = h / J
    r = pp["r"]
    delta = pp["delta"]
    kp, kd = batch.kp, batch.kd

    # --- friction constants ------------------------------------------------------------------
    Fc = pp["Fc"]
    b = pp["b"]
    F_const = Fc + (pp["k_r"] * pp["W"] if use_load else 0.0)       # (P,N) or (P,1)
    F_const = np.broadcast_to(F_const, (P, N))
    kg, km, kr_W = pp["k_g"], pp["k_m"], pp["k_r"] * pp["W"]
    dFs = pp["dFs"]
    inv_vs = 1.0 / pp["vs"]
    alpha = pp["alpha"]
    c_ls = pp["c_ls"]

    # --- delay: for sub-step si the delayed time in samples is k + si/S - d, d = delay/dt.
    # floor/frac of (si/S - d) do not depend on k, so they are precomputed per sub-step.
    d = pp["delay"][:, 0] / dt                                      # (P,)
    offs, fracs = [], []
    for si in range(S):
        c = si / S - d
        fl = np.floor(c)
        offs.append(fl.astype(np.int64))
        fracs.append((c - fl)[:, None])
    goal, te, qm = batch.goal, batch.te, batch.qm

    q = np.broadcast_to(batch.q0, (P, N)).copy()
    dq = np.broadcast_to(batch.dq0, (P, N)).copy()
    err = np.zeros((P, N))
    qrec = np.empty((T, P, N)) if record else None
    dqrec = np.empty((T, P, N)) if (record and record_dq) else None
    u = np.empty((P, N))

    for k in range(T):
        if record:
            qrec[k] = q
            if dqrec is not None:
                dqrec[k] = dq
        err += w[k] * np.abs(q - qm[k])
        for si in range(S):
            i0 = np.clip(k + offs[si], 0, T - 1)
            i1 = np.clip(k + offs[si] + 1, 0, T - 1)
            f = fracs[si]
            if zoh:   # the drive holds each 4 ms command until the next one arrives
                goal_d = goal[i0]
                en = te[i0] >= 0.5
            else:
                goal_d = goal[i0] * (1.0 - f) + goal[i1] * f         # (P,N)
                en = (te[i0] * (1.0 - f) + te[i1] * f) >= 0.5

            # firmware PD (firmware torque units) -> true torque
            np.multiply(kp, goal_d - q, out=u)
            u -= kd * dq
            np.clip(u, -tau_max, tau_max, out=u)
            tau_m = r * u * en

            tau_g = G * np.sin(q + delta)
            net = tau_m - tau_g

            v = np.abs(dq)
            F = F_const + b * v
            if use_load:
                Lload = kg * np.abs(tau_g) + km * np.abs(tau_m)
                F = F + Lload
            if use_stribeck:
                x = v * inv_vs
                z = np.exp(-(x ** alpha)) if alpha_free else np.exp(-(x * x))
                if use_ls:
                    F = F + (dFs + c_ls * (Lload + kr_W)) * z
                else:
                    F = F + dFs * z

            if off_scale:
                F = F * np.where(en, 1.0, foff)
            tau_stop = Jh * dq + net
            stop = np.abs(tau_stop) <= F
            dq = dq + (net - np.sign(tau_stop) * F) * hJ
            dq[stop] = 0.0
            np.clip(dq, -dq_clip, dq_clip, out=dq)
            q = q + dq * h

    mae = np.degrees(err / wsum)
    bad = ~np.isfinite(mae)
    if bad.any():
        mae[bad] = 1e3
    rec = None
    if record:
        rec = {"q": qrec}
        if dqrec is not None:
            rec["dq"] = dqrec
    return mae, rec


def energy(batch, pp: dict, q: np.ndarray, dq: np.ndarray) -> np.ndarray:
    """Mechanical energy 0.5 J dq^2 + G (1 - cos(q + delta)) for tests."""
    m, arm, L, tip = batch.mass, batch.arm, batch.L, batch.tip
    s = pp["s"]
    G = (m * s + 0.5 * arm) * G_ACC * L
    J = pp["armature"] + (m * s * s + arm / 3.0) * L * L + tip
    return 0.5 * J * dq * dq + G * (1.0 - np.cos(q + pp["delta"]))
