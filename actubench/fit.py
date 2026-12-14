"""Fit a model variant with real CMA-ES (cmaes.CMA ask/tell, whole population evaluated in one
batched call).

    actubench fit --motor rs03 --variant A3 [--holdout config:0.927@0.1] [--gens 300]
                         [--popsize 20] [--sigma 0.2] [--seed 0] [--workers 12] [--eval]

Objective: mean over the TRAIN logs of the per-log position MAE in degrees over the whole log
(driven + free swing, free-swing frames weighted by --w-free). Bifurcation logs (config
'bifurcation') are excluded unless --include-bifurcation. Parameters are mapped linearly from
their bounded box onto [0,1]^D, which CMA-ES searches with box bounds.

Parameters that no training log constrains (e.g. the zero offset of a mounting that only occurs
in the held-out set) are fixed at their init value during the fit and, unless --no-calibrate,
calibrated afterwards on the held-out logs with every other parameter frozen (reported as
'calibrated_on_test' in the output; the physics parameters never see test data).
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import time

import numpy as np
from cmaes import CMA

from .config import OUT_DIR, load_config
from .data import load_logs, parse_holdout, split_logs
from .model import VARIANTS, ParamSpace, load_params, save_params
from .objective import Evaluator, default_workers


def parse_kv(items):
    out = {}
    for it in items or []:
        k, _, v = it.partition("=")
        out[k.strip()] = v.strip()
    return out


def holdout_tag(spec: str) -> str:
    return (spec or "none").replace(":", "-").replace(",", "_").replace("@", "at")


def run_cma(evaluator: Evaluator, x0: np.ndarray, *, sigma: float, popsize: int, seed: int,
            gens: int, patience: int, tol: float, ckpt_path: str | None = None,
            ckpt_every: int = 10, resume: bool = False, log_every: int = 1, label: str = ""):
    """CMA-ES over [0,1]^D. Returns (best_x, best_f, history, stop_reason, seconds).

    `patience` counts generations since the search itself last improved. The starting point doesn't count:
    a lucky guess can beat the first hundred generations of a wide search that is still converging."""
    D = len(x0)
    state = None
    if resume and ckpt_path and os.path.exists(ckpt_path):
        with open(ckpt_path, "rb") as f:
            state = pickle.load(f)
        print(f"[fit] resumed from {ckpt_path} at generation {state['gen']}")
    if state is None:
        opt = CMA(mean=np.clip(x0, 0, 1), sigma=sigma, bounds=np.tile([0.0, 1.0], (D, 1)),
                  seed=seed, population_size=popsize)
        state = dict(opt=opt, gen=0, best_x=np.clip(x0, 0, 1), best_f=np.inf, history=[],
                     last_improve=0, search_best=np.inf, t_used=0.0)
        f0 = float(evaluator.objective_unit(state["best_x"][None, :])[0])
        state["best_f"] = f0
        print(f"[fit]{label} D={D} P={opt.population_size} initial objective {f0:.4f} deg")
    opt = state["opt"]
    stop_reason = "max_generations"
    t_start = time.time() - state["t_used"]
    while state["gen"] < gens:
        tg = time.time()
        xs = np.array([opt.ask() for _ in range(opt.population_size)])
        f = evaluator.objective_unit(xs)
        opt.tell(list(zip(xs, f)))
        state["gen"] += 1
        g = state["gen"]
        i = int(np.argmin(f))
        if f[i] < state["search_best"] - tol:
            state["last_improve"] = g
        state["search_best"] = min(state["search_best"], float(f[i]))
        if f[i] < state["best_f"]:
            state["best_f"] = float(f[i])
            state["best_x"] = xs[i].copy()
        dtg = time.time() - tg
        state["history"].append(dict(gen=g, best=state["best_f"], gen_best=float(f[i]),
                                     gen_mean=float(np.mean(f)), sigma=float(opt._sigma),
                                     sec=dtg))
        if log_every and (g % log_every == 0 or g == 1):
            print(f"[fit]{label} gen {g:4d}  best {state['best_f']:.4f}  gen-best {f[i]:.4f}  "
                  f"mean {np.mean(f):.4f}  sigma {opt._sigma:.3g}  {dtg:.2f}s/gen", flush=True)
        state["t_used"] = time.time() - t_start
        if ckpt_path and (g % ckpt_every == 0):
            with open(ckpt_path, "wb") as fh:
                pickle.dump(state, fh)
        if g - state["last_improve"] >= patience:
            stop_reason = f"no improvement > {tol} deg in {patience} generations"
            break
        if opt.should_stop():
            stop_reason = "cma.should_stop()"
            break
    if ckpt_path:
        with open(ckpt_path, "wb") as fh:
            pickle.dump(state, fh)
    return state["best_x"], state["best_f"], state["history"], stop_reason, state["t_used"]


def calibrate_nuisance(space_all: ParamSpace, values: dict, names: list, logs, dt, workers,
                       w_free, seed):
    """Fit only `names` (zero offsets / scales of held-out-only mounts or sessions) on `logs`,
    everything else frozen at `values`."""
    probe = ParamSpace(space_all.cfg, space_all.variant, logs, flag_overrides=space_all.flags)
    fixes = {d.name: values[d.name] for d in probe.defs if d.name not in names}
    space = ParamSpace(space_all.cfg, space_all.variant, logs, flag_overrides=space_all.flags,
                       fixes=fixes, init=values)
    free = [d.name for d in space.free_defs]
    ev = Evaluator(space, logs, dt, workers=workers, w_free=w_free)
    try:
        if space.D == 0:
            return {}
        if space.D == 1:
            lo, hi = 0.0, 1.0                              # one parameter: narrow a grid
            for _ in range(6):
                g = np.linspace(lo, hi, 25)
                i = int(np.argmin(ev.objective_unit(g[:, None])))
                lo, hi = g[max(i - 1, 0)], g[min(i + 1, 24)]
            best = np.array([g[i]])
        else:
            best, _, _, _, _ = run_cma(ev, space.x0_unit(), sigma=0.2, popsize=12, seed=seed,
                                       gens=60, patience=15, tol=1e-4, log_every=0,
                                       label=" [calib]")
        vals = space.values_dict(best)
        return {k: vals[k] for k in free}
    finally:
        ev.close()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--motor", required=True, help="config name (configs/<motor>.json) or path")
    ap.add_argument("--variant", required=True, choices=list(VARIANTS))
    ap.add_argument("--holdout", default=None,
                    help="none | config:M@L[@S],... | length:L | kp:K | session:S | mount:ID "
                         "(default: config 'default_holdout')")
    ap.add_argument("--never-use", default=None, metavar="SPEC",
                    help="recordings to drop completely, neither fitted nor scored (same form as --holdout)")
    ap.add_argument("--include-bifurcation", action="store_true",
                    help="put the bifurcation (stuck/fell) logs into the MAE objective")
    ap.add_argument("--w-free", type=float, default=1.0, help="weight of free-swing frames")
    ap.add_argument("--gens", type=int, default=300)
    ap.add_argument("--popsize", type=int, default=20)
    ap.add_argument("--sigma", type=float, default=0.2, help="initial CMA step in unit-box units")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--patience", type=int, default=60)
    ap.add_argument("--tol", type=float, default=1e-4, help="deg; improvement counted by --patience")
    ap.add_argument("--workers", type=int, default=None, help=f"processes (default {default_workers()})")
    ap.add_argument("--substeps", type=int, default=None, help="override the variant's sub-steps")
    ap.add_argument("--flag", action="append", default=[], help="variant flag override key=value")
    ap.add_argument("--fix", action="append", default=[], help="fix a parameter: name=value")
    ap.add_argument("--init-from", default=None, help="warm start from a params JSON")
    ap.add_argument("--no-calibrate", action="store_true",
                    help="leave held-out-only nuisance parameters at their init value")
    ap.add_argument("--out", default=None, help="output params JSON")
    ap.add_argument("--checkpoint-every", type=int, default=10)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--log-every", type=int, default=10, help="print every N generations (0: off)")
    ap.add_argument("--eval", action="store_true",
                    help="run actubench.evaluate on the result (per-log CSV + summary next to it)")
    a = ap.parse_args(argv)

    cfg = load_config(a.motor)
    holdout = a.holdout if a.holdout is not None else cfg["default_holdout"]
    logs = load_logs(cfg)
    if a.never_use:
        hidden = parse_holdout(a.never_use)
        logs = [l for l in logs if not hidden(l)]
    train, test, bif, excl = split_logs(logs, holdout, a.include_bifurcation)
    print(f"[fit] {cfg.motor} {a.variant}: {len(logs)} logs -> train {len(train)}, test {len(test)}, "
          f"bifurcation (scored separately) {len(bif)}, excluded {len(excl)}; holdout '{holdout}'")
    flag_over = parse_kv(a.flag)
    if a.substeps is not None:
        flag_over["substeps"] = a.substeps
    fixes = {k: float(v) for k, v in parse_kv(a.fix).items()}
    init = {}
    if a.init_from:
        init = load_params(a.init_from)["values"]

    # Space over every scored log so that all mounts/sessions get a named parameter.
    space_all = ParamSpace(cfg, a.variant, train + test + bif, flag_over, fixes, init)
    trained = set()
    for key in ("delta", "r", "s"):
        trained |= {n for n in space_all.bind(train)[key] if n}
    unconstrained = [d.name for d in space_all.free_defs
                     if d.kind in ("delta", "r", "s") and d.name not in trained]
    fit_fixes = dict(fixes)
    fit_fixes.update({n: space_all.byname[n].value for n in unconstrained})
    space = ParamSpace(cfg, a.variant, train + test + bif, flag_over, fit_fixes, init)
    if unconstrained:
        print(f"[fit] not constrained by training logs (fixed during fit): {unconstrained}")
    print("[fit] free parameters: " + ", ".join(d.name for d in space.free_defs))

    run = f"{cfg.motor}_{a.variant}_{holdout_tag(holdout)}_s{a.seed}"
    out = a.out or os.path.join(OUT_DIR, cfg.motor, run + ".json")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    ckpt = os.path.splitext(out)[0] + ".ckpt.pkl"

    workers = a.workers if a.workers is not None else default_workers()
    t0 = time.time()
    ev = Evaluator(space, train, cfg["dt"], workers=workers, w_free=a.w_free)
    try:
        best_x, best_f, hist, reason, t_used = run_cma(
            ev, space.x0_unit(), sigma=a.sigma, popsize=a.popsize, seed=a.seed, gens=a.gens,
            patience=a.patience, tol=a.tol, ckpt_path=ckpt, ckpt_every=a.checkpoint_every,
            resume=a.resume, log_every=a.log_every)
    finally:
        ev.close()
    values = space.values_dict(best_x)
    print(f"[fit] done: {reason}; best train objective {best_f:.4f} deg after "
          f"{len(hist)} generations, {t_used:.1f}s")

    calibrated = {}
    if unconstrained and test and not a.no_calibrate:
        calibrated = calibrate_nuisance(space_all, values, unconstrained, test, cfg["dt"],
                                        workers, a.w_free, a.seed)
        values.update(calibrated)
        print(f"[fit] calibrated on held-out logs (nuisance only): {calibrated}")

    # Final scores with the stored values (train / test)
    scores = {}
    for label, subset in (("train", train), ("test", test)):
        if subset:
            with Evaluator(space_all, subset, cfg["dt"], workers=workers, w_free=1.0) as e2:
                mae = e2.per_log_values(space_all.population_from_values(values, 1))[0]
            scores[label] = float(mae.mean())
    print(f"[fit] final unweighted mean MAE: {scores}")

    save_params(out, space_all, values, extra={
        "fit": dict(
            objective="mean per-log position MAE [deg], whole log, free frames weight %g" % a.w_free,
            best_train_objective=best_f, scores=scores, holdout=holdout,
            include_bifurcation=a.include_bifurcation, w_free=a.w_free, seed=a.seed,
            popsize=a.popsize, sigma0=a.sigma, generations=len(hist), max_generations=a.gens,
            stop_reason=reason, seconds=t_used, wall_seconds=time.time() - t0, workers=workers,
            n_train=len(train), n_test=len(test), n_bifurcation=len(bif), n_excluded=len(excl),
            fixed_during_fit=unconstrained, calibrated_on_test=calibrated,
            user_fixes=fixes, init_from=a.init_from,
            train_logs=[l.name for l in train], test_logs=[l.name for l in test]),
        "history": hist,
    })
    print(f"[fit] wrote {out}")
    if a.eval:
        from . import evaluate
        evaluate.main(["--motor", a.motor, "--params", out])
    return out


if __name__ == "__main__":
    main()
