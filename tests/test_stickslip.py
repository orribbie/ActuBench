"""Stick/slip sanity of the friction budget.

1. A released arm (torque off, at rest) whose gravity torque is below the static breakaway level
   stays exactly put; slightly above it, it falls. Checked for A2 (Fs = Fc + dFs) and A3 (static
   level Fs + k_g|G sin| + k_r W), at 0.97x and 1.03x the analytic threshold, with 1 and 2 sub-steps.
2. The same through a realistic drop: PD holds the arm (torque on), then torque is cut.
3. A sliding arm comes to rest where gravity < static level (it never creeps afterwards).
4. Energy never increases under friction:
   a) per step (substeps=1): friction only shrinks the frictionless velocity update and never
      reverses it, |dq_next| <= |dq_free| and dq_next * dq_free >= 0;
   b) whole release: E(t) <= E(0) + (integrator's own frictionless energy wobble), turning-point
      energies strictly decrease, final energy < initial.

    python tests/test_stickslip.py
"""
import numpy as np

import _common  # noqa: F401
from _common import Checker

from actubench.config import load_config
from actubench.data import outcome
from actubench.model import ParamSpace
from actubench.sim import G_ACC, energy
from actubench.synth import make_log, simulate_values
from actubench.data import Batch

CFG = load_config("rs03")
DT = CFG["dt"]
MOUNT, SESS = "synthetic_mount", "synthetic"
BASE = {"armature": 0.085, "delay": 0.0, "Fc": 0.30, "dFs": 0.20, "vs": 0.05, "alpha": 2.0,
        "b": 0.02, "k_g": 0.0, "k_r": 0.0, "k_m": 0.0, "c_ls": 0.0,
        f"delta[{MOUNT}]": 0.0, f"r[{SESS}]": 1.0}
LOADV = dict(BASE, k_g=0.08, k_r=0.004, k_m=0.03)


def space(variant, logs, substeps):
    return ParamSpace(CFG, variant, logs, flag_overrides={"substeps": substeps})


def threshold_angle(values, mass, L, arm=0.0):
    """Release angle at which gravity equals the static friction level (torque off)."""
    G = (mass + arm / 2) * G_ACC * L
    W = (mass + arm) * G_ACC
    Fs = values["Fc"] + values["dFs"] + values["k_r"] * W * (1 + values["c_ls"])
    return np.arcsin(Fs / (G * (1 - values["k_g"] * (1 + values["c_ls"]))))


def main():
    ck = Checker("test_stickslip")
    mass, L = 0.927, 0.1

    # 1. release from rest ---------------------------------------------------------------------
    for variant, vals in (("A2", BASE), ("A3", LOADV)):
        th = threshold_angle(vals, mass, L)
        for S in (1, 2):
            logs = [make_log(f"rel_{f}", mass=mass, length=L, q0=np.arcsin(f * np.sin(th)))
                    for f in (0.97, 1.03)]
            sp = space(variant, logs, S)
            q, _, _ = simulate_values(sp, logs, vals, DT)
            disp = np.degrees(np.abs(q - q[0]).max(axis=0))
            ck.check(f"{variant} S={S}: release at 0.97x breakaway (q0={np.degrees(logs[0].q[0]):.2f} deg) stays put",
                     disp[0] == 0.0, f"max displacement {disp[0]:.3g} deg")
            ck.check(f"{variant} S={S}: release at 1.03x breakaway (q0={np.degrees(logs[1].q[0]):.2f} deg) falls",
                     disp[1] > 10.0, f"max displacement {disp[1]:.1f} deg")

    # 2. PD hold then drop ------------------------------------------------------------------------
    for variant, vals in (("A2", BASE), ("A3", LOADV)):
        th = threshold_angle(vals, mass, L)
        logs = []
        T, rel = 600, 250
        for f in (0.9, 1.1):
            qg = np.arcsin(min(f * np.sin(th), 1.0))
            te = np.zeros(T, dtype=bool)
            te[:rel] = True
            logs.append(make_log(f"drop_{f}", mass=mass, length=L, kp=40.0, kd=1.8, T=T,
                                 q0=qg, goal=np.full(T, qg), te=te))
        sp = space(variant, logs, 2)
        q, _, _ = simulate_values(sp, logs, vals, DT)
        res = [outcome(q[:, j], logs[j].free_segment(), CFG["stuck_threshold_deg"])
               for j in range(2)]
        # Hold angle differs slightly from the goal (PD sags under gravity): report it.
        held = np.degrees(q[rel, :])
        ck.check(f"{variant}: PD hold then release below breakaway -> stuck", res[0] == "stuck",
                 f"release at {held[0]:.2f} deg (threshold {np.degrees(th):.2f})")
        ck.check(f"{variant}: PD hold then release above breakaway -> fell", res[1] == "fell",
                 f"release at {held[1]:.2f} deg")

    # 3. sliding arm stops and stays ----------------------------------------------------------------
    for variant, vals in (("A2", BASE), ("A3", LOADV)):
        logs = [make_log("slide", mass=2.29, length=L, q0=np.radians(70.0), T=1500)]
        sp = space(variant, logs, 2)
        q, dq, _ = simulate_values(sp, logs, vals, DT, record_dq=True)
        q, dq = q[:, 0], dq[:, 0]
        still = np.flatnonzero(np.abs(dq) > 0)
        last_move = still[-1] if len(still) else 0
        th = threshold_angle(vals, 2.29, L)
        final = abs(q[-1])
        ck.check(f"{variant}: sliding 2.29 kg arm comes to rest inside the stiction band",
                 last_move < len(q) - 50 and final <= th + 1e-9,
                 f"last motion at sample {last_move}, rests at {np.degrees(q[-1]):.2f} deg, "
                 f"band +/-{np.degrees(th):.2f} deg")

    # 4. energy -----------------------------------------------------------------------------------
    for variant, vals0 in (("A2", BASE), ("A3", LOADV)):
        for m0 in (0.247, 2.29):
            vals = vals0
            # light arm: friction scaled down so that it actually swings (G sin 80 deg ~ 0.25 N.m)
            if m0 < 1.0:
                vals = dict(vals, Fc=0.2 * vals["Fc"], dFs=0.2 * vals["dFs"], k_r=0.2 * vals["k_r"])
            logs = [make_log("E", mass=m0, length=L, arm_mass=0.02, q0=np.radians(80.0), T=1500)]
            batch = Batch(logs, DT)
            for S in (1, 2):
                sp = space(variant, logs, S)
                q, dq, _ = simulate_values(sp, logs, vals, DT, record_dq=True)
                pp = ParamSpace.physical(sp.population_from_values(vals, 1), sp.bind(logs))
                E = energy(batch, pp, q[:, None, :], dq[:, None, :])[:, 0, 0]
                free_vals = dict(vals, Fc=0.0, dFs=0.0, b=0.0, k_g=0.0, k_r=0.0, k_m=0.0)
                q0_, dq0_, _ = simulate_values(sp, logs, free_vals, DT, record_dq=True)
                E0 = energy(batch, pp, q0_[:, None, :], dq0_[:, None, :])[:, 0, 0]
                wobble = float(np.max(np.abs(E0 - E0[0])))
                tp = np.flatnonzero(np.sign(dq[1:, 0]) != np.sign(dq[:-1, 0])) + 1
                Etp = E[tp]
                ok = (E.max() <= E[0] + wobble + 1e-12) and np.all(np.diff(Etp) < 1e-12) \
                    and E[-1] < E[0] and len(Etp) >= 2
                ck.check(f"{variant} S={S} m={m0}: energy envelope never increases", ok,
                         f"E0 {E[0]:.4f} J, max {E.max():.4f} (frictionless wobble {wobble:.2e}), "
                         f"final {E[-1]:.4f}, {len(Etp)} turning points")
                if S == 1:
                    # per-step structural check from recorded states
                    J = pp["armature"][0, 0] + (m0 + 0.02 / 3) * L * L
                    G = (m0 + 0.01) * G_ACC * L
                    dq_free = dq[:-1, 0] - G * np.sin(q[:-1, 0]) * DT / J
                    dqn = dq[1:, 0]
                    ok = np.all(np.abs(dqn) <= np.abs(dq_free) + 1e-12) and \
                        np.all(dqn * dq_free >= -1e-15)
                    ck.check(f"{variant} S=1 m={m0}: friction never adds speed or reverses motion "
                             f"in a step", ok,
                             f"max(|dq_next|-|dq_free|) = {np.max(np.abs(dqn) - np.abs(dq_free)):.2e}")
    ck.finish()


if __name__ == "__main__":
    main()
