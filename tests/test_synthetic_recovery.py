"""Synthetic recovery: generate logs from KNOWN A3 parameters on the real headers and real
goal / torque_enable sequences (every non-bifurcation log of the motor), fit A3 from the config's
initial values with the real CMA-ES fitter, and compare the recovered parameters to the truth.

Noise-free by default (the test is about identifiability + optimizer + simulator consistency);
--noise-deg adds white encoder noise.

    python tests/test_synthetic_recovery.py [--motor rs06] [--gens 400] [--noise-deg 0]
"""
import argparse
import time

import numpy as np

import _common  # noqa: F401
from _common import Checker

from actubench.config import load_config
from actubench.data import load_logs, split_logs
from actubench.fit import run_cma
from actubench.model import ParamSpace
from actubench.objective import Evaluator
from actubench.synth import synthetic_copies

# Physically plausible "truth" per motor (all inside the config bounds, away from the inits).
TRUTH = {
    "rs03": dict(armature=0.090, delay=0.0015, Fc=0.30, dFs=0.15, vs=0.06, b=0.04, k_g=0.03,
                 k_r=0.004, k_m=0.015),
    "rs06": dict(armature=0.0200, delay=0.0015, Fc=0.12, dFs=0.08, vs=0.06, b=0.025, k_g=0.04,
                 k_r=0.003, k_m=0.015),
}
DELTAS = [-0.12, -0.05, 0.03]

# Tolerances: absolute, in the parameter's units (what matters for simulation fidelity).
TOL = dict(armature=("rel", 0.03), delay=("abs", 0.0005), Fc=("abs", 0.03), dFs=("abs", 0.04),
           Fs=("abs", 0.03), vs=("abs", 0.04), b=("abs", 0.01), k_g=("abs", 0.015),
           k_r=("abs", 0.002), k_m=("abs", 0.015), delta=("abs", np.radians(0.1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--motor", default="rs06")
    ap.add_argument("--gens", type=int, default=400)
    ap.add_argument("--popsize", type=int, default=20)
    ap.add_argument("--noise-deg", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    ck = Checker(f"test_synthetic_recovery[{a.motor}]")
    cfg = load_config(a.motor)
    logs = load_logs(cfg)
    train, _, _, _ = split_logs(logs, "none")          # bifurcation logs left out as in a fit
    space = ParamSpace(cfg, "A3", train)
    truth = dict(TRUTH[a.motor])
    for i, m in enumerate(space.mounts):
        truth[f"delta[{m}]"] = DELTAS[i % len(DELTAS)]
    full_truth = {d.name: truth.get(d.name, d.value) for d in space.defs}
    print(f"{a.motor}: {len(train)} synthetic logs, A3 free: {[d.name for d in space.free_defs]}")
    print("truth: " + ", ".join(f"{k}={v:.5g}" for k, v in full_truth.items()))

    syn = synthetic_copies(space, train, full_truth, cfg["dt"], noise_deg=a.noise_deg,
                           seed=a.seed)
    t0 = time.time()
    with Evaluator(space, syn, cfg["dt"]) as ev:
        f_true = float(ev.objective_unit(space.unit_from_values(full_truth)[None, :])[0])
        best_x, best_f, hist, reason, _ = run_cma(
            ev, space.x0_unit(), sigma=0.2, popsize=a.popsize, seed=a.seed, gens=a.gens,
            patience=80, tol=1e-5, log_every=25, label=" [synthetic]")
    est = space.values_dict(best_x)
    print(f"fit: {len(hist)} generations, {time.time() - t0:.1f}s, {reason}; objective at "
          f"truth {f_true:.2e} deg, fitted {best_f:.4f} deg")
    floor = 0.05 if a.noise_deg == 0 else 0.8 * a.noise_deg + 0.05
    ck.check("objective at the true parameters ~ noise level", f_true < floor, f"{f_true:.3g} deg")
    ck.check("fitted objective reaches the noise floor", best_f < floor,
             f"{best_f:.4f} deg (floor {floor})")

    est["Fs"] = est["Fc"] + est["dFs"]
    full_truth["Fs"] = full_truth["Fc"] + full_truth["dFs"]
    print(f"{'param':34s} {'truth':>10s} {'fitted':>10s} {'error':>10s}  tol")
    for name in [d.name for d in space.free_defs] + ["Fs"]:
        kind = name.split("[")[0]
        mode, tol = TOL[kind]
        t, e = full_truth[name], est[name]
        err = abs(e - t) / abs(t) if mode == "rel" else abs(e - t)
        ok = err <= tol
        shown = f"{np.degrees(e - t):+.4f} deg" if kind == "delta" else f"{e - t:+.3g}"
        print(f"{name:34s} {t:10.5g} {e:10.5g} {shown:>12s}  {mode} {tol:.3g}"
              f"{'' if ok else '   <-- outside tolerance'}")
        ck.check(f"recovered {name}", ok)
    ck.finish()


if __name__ == "__main__":
    main()
