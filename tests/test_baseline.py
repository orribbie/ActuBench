"""The baseline simulator (actubench.compat) reproduces BAM itself.

tests/bam_reference.npz holds trajectories produced by BAM's own Simulator (Rhoban/bam, with a
Robstride actuator class added) for models m1..m6 on a few bundled logs. Three checks:
  1. compat.rollout_bam gives the same trajectories;
  2. variant A0 of this package equals BAM m1 with the whole-PD torque scale;
  3. the two laws really differ, so check 1 is not trivially satisfied.

    python tests/test_baseline.py
"""
import json
import os

import numpy as np

import _common  # noqa: F401  (sys.path)
from _common import TEST_DIR, Checker

from actubench import compat, sim
from actubench.config import load_config
from actubench.data import Batch, load_logs
from actubench.model import ParamSpace


def mae_deg(a, b):
    return float(np.degrees(np.abs(a - b).mean(axis=0)).max())


def main():
    ck = Checker("test_baseline")
    ref = np.load(os.path.join(TEST_DIR, "bam_reference.npz"))
    cases = json.loads(str(ref["cases"]))
    data = {}
    for motor in ("rs03", "rs06"):
        cfg = load_config(motor)
        names = json.loads(str(ref["logs"]))[motor]
        logs = [l for l in load_logs(cfg) if l.name in names]
        logs.sort(key=lambda l: names.index(l.name))
        data[motor] = cfg, logs, Batch(logs, cfg["dt"])
    for i, (motor, label, params) in enumerate(cases):
        cfg, logs, batch = data[motor]
        q_bam = ref[f"q{i}"]
        _, q = compat.rollout_bam(batch, params, record=True)
        d = mae_deg(q, q_bam)
        ck.check(f"{motor} {label}: compat == BAM on {len(logs)} logs", d < 1e-6, f"{d:.1e} deg")
        if params["actuator"] == "rs03kd":
            space = ParamSpace(cfg, "A0", logs)
            values = compat.bam_to_A0_values(params)
            pp = ParamSpace.physical(space.population_from_values(values, 1), space.bind(logs))
            _, rec = sim.rollout(batch, pp, space.flags, space.tau_max, record=True)
            d0 = mae_deg(rec["q"][:, 0, :], q_bam)
            ck.check("variant A0 == BAM m1 with the whole-PD torque scale", d0 < 1e-6, f"{d0:.1e} deg")
            _, q_kp = compat.rollout_bam(batch, dict(params, actuator="rs03"), record=True)
            ck.check("scaling kp only gives a different trajectory", mae_deg(q_kp, q_bam) > 0.01,
                     f"{mae_deg(q_kp, q_bam):.2f} deg")
    ck.finish()


if __name__ == "__main__":
    main()
