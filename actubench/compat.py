"""Baseline simulator: BAM friction models m1..m6 on a Robstride drive, vectorized over logs.

Derived from BAM (https://github.com/Rhoban/bam), Copyright 2025 Marc Duclusaud & Gregoire Passault,
licensed under the Apache License 2.0. Ported from bam/simulate.py and bam/model.py and modified:
vectorized over logs, and given the Robstride MIT-mode control laws below (BAM has no Robstride
actuator). The order of floating-point operations follows BAM on purpose, so trajectories agree to
round-off; tests/test_baseline.py checks this against trajectories produced by BAM itself.

Two control laws:
    rs03, rs06   ratio scales the kp term only (the form used by BAM's Unitree actuator)
    rs03kd       ratio scales the whole clipped PD output, kp and kd alike
"""

from __future__ import annotations

import numpy as np

# model name -> (load_dependent, directional, stribeck, quadratic), as in bam/model.py `models`
BAM_MODELS = {
    "m1": (False, False, False, False),
    "m2": (False, False, True, False),
    "m3": (True, False, False, False),
    "m4": (True, False, True, False),
    "m5": (True, True, True, False),
    "m6": (True, True, True, True),
}
# actuator name -> does the torque scale multiply the whole PD output?
BAM_ACTUATORS = {"rs03": False, "rs06": False, "el05": False, "rs03kd": True}


def fractional_delay_shift(goal: np.ndarray, delay: float, dt: float) -> np.ndarray:
    """Copy of bam.simulate.fractional_delay_shift."""
    n = goal.shape[0]
    d = delay / dt
    d0 = int(np.floor(d))
    frac = d - d0
    idx = np.arange(n)
    i0 = np.clip(idx - d0, 0, n - 1)
    i1 = np.clip(idx - d0 - 1, 0, n - 1)
    return (1.0 - frac) * goal[i0] + frac * goal[i1]


def _frictions(p: dict, flags, motor_torque, external_torque, dtheta):
    """Port of bam.model.Model.compute_frictions -> (frictionloss, damping)."""
    load_dependent, directional, stribeck, quadratic = flags
    if directional:
        gearbox_torque = np.abs(external_torque * p["load_friction_external"]
                                - motor_torque * p["load_friction_motor"])
        if stribeck:
            gearbox_torque_stribeck = np.abs(
                external_torque * p["load_friction_external_stribeck"]
                - motor_torque * p["load_friction_motor_stribeck"])
    else:
        gearbox_torque = np.abs(external_torque - motor_torque)
    if stribeck:
        stribeck_coeff = np.exp(-(np.abs(dtheta / p["dtheta_stribeck"]) ** p["alpha"]))
    frictionloss = p["friction_base"]
    if load_dependent:
        if directional:
            frictionloss = frictionloss + gearbox_torque
        else:
            frictionloss = frictionloss + p["load_friction_base"] * gearbox_torque
    if stribeck:
        frictionloss = frictionloss + stribeck_coeff * p["friction_stribeck"]
        if load_dependent:
            if directional:
                frictionloss = frictionloss + gearbox_torque_stribeck * stribeck_coeff
            else:
                frictionloss = frictionloss + (p["load_friction_stribeck"] * gearbox_torque
                                               * stribeck_coeff)
            if quadratic:
                enable_quadratic = np.sign(external_torque) != np.sign(motor_torque)
                direction_motor = np.abs(external_torque) < np.abs(motor_torque)
                direction_external = np.abs(external_torque) > np.abs(motor_torque)
                gearbox_torque2_motor = p["load_friction_external_quad"] * np.abs(external_torque) ** 2
                gearbox_torque2_external = p["load_friction_motor_quad"] * np.abs(motor_torque) ** 2
                frictionloss = frictionloss + (
                    stribeck_coeff
                    * (direction_motor * gearbox_torque2_motor
                       + direction_external * gearbox_torque2_external)
                    * enable_quadratic)
    damping = p["friction_viscous"]
    return frictionloss, damping


def rollout_bam(batch, p: dict, w: np.ndarray | None = None, record: bool = True):
    """Roll out a BAM params dict over a batch exactly like
    Simulator(model).rollout_log(batch, reset_period=None, simulate_control=True).

    :returns: (mae_deg (N,), q_sim (T,N) or None)
    """
    flags = BAM_MODELS[p["model"]]
    kd_scaled = BAM_ACTUATORS[p["actuator"]]
    dt = batch.dt
    T = batch.T
    ratio = p["ratio"]
    max_torque = p["max_torque"]
    q_offset = p["q_offset"]
    delay = p.get("command_delay", 0.0)
    goal = batch.goal
    if delay is not None and delay > 0.0:
        goal = fractional_delay_shift(goal, delay, dt)
    te = batch.te > 0.5
    kp, kd = batch.kp, batch.kd
    mass, arm, L, tip = batch.mass, batch.arm, batch.L, batch.tip

    # Pendulum.compute_mass + actuator.get_extra_inertia (same operation order)
    inertia = mass * L ** 2
    inertia = inertia + (arm / 3) * L ** 2
    inertia = inertia + tip
    inertia = inertia + p["armature"]
    g = -9.80665

    if w is None:
        w = batch.weights()
    wsum = w.sum(axis=0)
    q = batch.q0.copy()
    dq = batch.dq0.copy()
    err = np.zeros(batch.N)
    qrec = np.empty((T, batch.N)) if record else None
    for k in range(T):
        if record:
            qrec[k] = q
        err += w[k] * np.abs(q - batch.qm[k])
        # RobstrideActuator.compute_control (MIT PD, zero target velocity)
        if kd_scaled:
            torque = (goal[k] - q) * kp + kd * (0.0 - dq)
            control = np.clip(torque, -max_torque, max_torque) * ratio
        else:
            torque = (goal[k] - q) * kp * ratio + kd * (0.0 - dq)
            control = np.clip(torque, -max_torque, max_torque)
        # Simulator.step
        qo = q + q_offset
        bias_torque = (mass + arm / 2) * g * L * np.sin(qo)
        motor_torque = control * te[k]
        frictionloss, damping = _frictions(p, flags, motor_torque, bias_torque, dq)
        net_torque = motor_torque + bias_torque
        tau_stop = (inertia / dt) * dq + net_torque
        static_friction = -np.sign(tau_stop) * np.minimum(
            np.abs(tau_stop), frictionloss + damping * np.abs(dq))
        net_torque = net_torque + static_friction
        angular_acceleration = net_torque / inertia
        dq = dq + angular_acceleration * dt
        dq = np.clip(dq, -100.0, 100.0)
        q = q + dq * dt
    mae = np.degrees(err / wsum)
    mae[~np.isfinite(mae)] = 1e3
    return mae, qrec


def bam_to_A0_values(p: dict) -> dict:
    """Map an m1 BAM params dict (rs03kd law) onto the new model's A0 parameter names."""
    if p["model"] != "m1":
        raise ValueError("only m1 params map onto A0")
    return {"armature": p["armature"], "delay": p.get("command_delay", 0.0),
            "Fc": p["friction_base"], "b": p["friction_viscous"],
            "delta": p["q_offset"], "r": p["ratio"]}
