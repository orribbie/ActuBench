"""Find the right model for a motor and fit it. This automates what was done by hand for RS03, RS06 and EL05.

    actubench identify --motor mymotor                          # minutes to an hour, depends on cores
    actubench identify --motor mymotor --quick                  # rough first look
    actubench identify --motor mymotor --final-test length:0.2  # keep one condition out of every decision

1. Each load and each arm length is left out in turn. Every candidate friction model is fitted on the
   rest and scored on what was left out.
2. Drive effects (holding commands, different friction with torque off, refitted torque scale) are
   added one at a time while they help. The friction models are then compared once more with them.
3. The winner is fitted to everything.

A model's score is its error relative to plain sliding and viscous friction, averaged over the
conditions left out. Driven motion and drops count equally, because a few drops with large errors
would otherwise decide everything. --drop-weight 0 ignores drops, for robots whose motors are always on.
Extra terms are kept only when they lower the score by more than --margin.

Writes models/<motor>.json and out/<motor>/identify/report.md with figures. Finished fits are reused, so
an interrupted run picks up where it stopped.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import multiprocessing as mp
import os
import shutil
import time
import traceback

import numpy as np

from . import fit
from .config import OUT_DIR, WORKSPACE, load_config
from .data import load_logs, parse_holdout, split_logs
from .evaluate import simulate_params
from .model import load_params, space_for_params

# Friction models, simplest first: name -> (variant, what it is)
FRICTION = {
    "plain": ("A1", "sliding + viscous friction"),
    "load": ("A7", "sliding + viscous + load-dependent friction"),
    "breakaway": ("A2", "sliding + viscous + breakaway friction"),
    "breakaway+load": ("A3", "sliding + viscous + breakaway + load-dependent friction"),
}
# Drive effects tried on top of the chosen friction: name -> (flags, what it is)
EFFECTS = {
    "hold": ({"zoh": "true"}, "the drive holds each command until the next one"),
    "off": ({"off_scale": "true"}, "friction differs while torque is off"),
    "scale": ({"scale": "session_free"}, "torque scale refitted instead of taken from the sweeps"),
}
BASELINE = "A0"
FIT_CODE = ("data.py", "sim.py", "model.py", "objective.py", "fit.py")


def conditions(logs, min_train=0.3):
    """Hold out every load (at each arm length), and every arm length when there are several."""
    usable = [l for l in logs if not l.exclude and not l.bifurcation]
    specs = [f"config:{m:g}@{L:g}" for L, m in sorted({(l.length, l.mass) for l in usable})]
    lengths = sorted({l.length for l in usable})
    if len(lengths) > 1:
        specs += [f"length:{L:g}" for L in lengths]
    keep = []
    for s in specs:
        test = parse_holdout(s)
        rest = [l for l in usable if not test(l)]
        if len(rest) >= min_train * len(usable) and len({l.mass for l in rest}) > 1:
            keep.append(s)
    return keep


def substeps_for(cfg, logs, r=1.3):
    """Enough sub-steps for a stable simulation: at most 2 ms each, and damping well resolved."""
    J = cfg.get("armature_nominal") or cfg.init("armature", "armature")
    stiff = max(l.kd * r * cfg["dt"] / (J + (l.mass + l.arm_mass / 3) * l.length ** 2) for l in logs)
    return int(min(16, max(2, np.ceil(cfg["dt"] / 0.002 - 1e-9), np.ceil(stiff / 1.1))))


def per_log(cfg, doc, logs):
    """Mean absolute angle error of each recording, in degrees."""
    with contextlib.redirect_stdout(None):
        q, _ = simulate_params(cfg, doc, logs)
    return np.array([np.degrees(np.mean(np.abs(q[: len(l.t), i] - l.q))) for i, l in enumerate(logs)])


def split_error(cfg, doc, logs):
    """{'driven': mean error, 'drops': mean error}, None where there are no such recordings."""
    e, drop = per_log(cfg, doc, logs), np.array([l.is_drop for l in logs])
    return {k: float(e[m].mean()) if m.any() else None for k, m in (("driven", ~drop), ("drops", drop))}


def relative(errors, reference, drop_weight=0.5):
    """Geometric mean over conditions of error / reference error. 1 = the same, 0.5 = half the error."""
    logs = {}
    for kind in ("driven", "drops"):
        r = [np.log(max(errors[h][kind], 1e-6) / max(reference[h][kind], 1e-6)) for h in errors
             if errors[h][kind] is not None and reference[h][kind] is not None]
        if r:
            logs[kind] = float(np.mean(r))
    if len(logs) == 2:
        return float(np.exp((1 - drop_weight) * logs["driven"] + drop_weight * logs["drops"]))
    return float(np.exp(next(iter(logs.values()))))


def _job(job):
    """Run one fit in a worker process with its output in a log file. Returns (key, path, error)."""
    key, argv, out = job
    if os.path.exists(out):
        return key, out, None
    tmp = out + ".part"
    try:
        with open(out[:-5] + ".log", "w") as f, contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
            fit.main([*argv, "--out", tmp + ".json", "--workers", "1"])
        os.replace(tmp + ".json", out)
        with contextlib.suppress(FileNotFoundError):
            os.remove(tmp + ".ckpt.pkl")
        return key, out, None
    except BaseException as e:                              # noqa: BLE001  (reported by the parent)
        return key, None, f"{type(e).__name__}: {e}\n{traceback.format_exc()}"


class Identifier:
    def __init__(self, motor, seeds=2, jobs=None, quick=False, holdouts=None, final_test=None, margin=0.03,
                 drop_weight=0.5):
        self.cfg = load_config(motor)
        self.logs = load_logs(self.cfg)
        self.final_test, self.margin, self.drop_weight = final_test, margin, drop_weight
        self.quick, self.seeds = quick, 1 if quick else seeds
        self.full = ["--gens", "600", "--patience", "80", "--popsize", "20"]
        self.budget = ["--gens", "100", "--patience", "30", "--popsize", "40"] if quick else self.full
        self.jobs = jobs or max(1, (os.cpu_count() or 2) - 1)
        hidden = parse_holdout(final_test)
        if final_test and not any(hidden(l) for l in self.logs):
            raise SystemExit(f"--final-test {final_test} matches no recordings")
        self.work = [l for l in self.logs if not hidden(l)]          # everything decisions may look at
        self.holdouts = holdouts or conditions(self.work)
        if len(self.holdouts) < 2:
            raise SystemExit("not enough variety to test a model: record at least three weights")
        self.sub = substeps_for(self.cfg, self.logs)
        # A fit depends on the config, the recordings, the settings and the fitting code. Change one and
        # it runs again.
        h = hashlib.sha256()
        here = os.path.dirname(os.path.abspath(__file__))
        for p in (self.cfg["config_path"], *(os.path.join(here, f) for f in FIT_CODE)):
            with open(p, "rb") as f:
                h.update(f.read())
        for l in self.logs:
            h.update(f"{l.name}{os.path.getsize(l.path)}".encode())
        h.update(repr((self.budget, self.sub, final_test)).encode())
        self.dir = os.path.join(OUT_DIR, self.cfg.motor, "identify")
        self.fits = os.path.join(self.dir, "fits", h.hexdigest()[:10])
        os.makedirs(self.fits, exist_ok=True)
        self.models, self.errors, self.docs, self.n_fits = {}, {}, {}, 0

    # ------------------------------------------------------------------------------------------
    def argv(self, variant, flags, holdout, seed, budget):
        sub = max(1, int(np.ceil(self.sub / 2))) if variant == BASELINE else self.sub
        a = ["--motor", self.cfg["config_path"], "--variant", variant, "--holdout", holdout, "--seed", str(seed),
             "--substeps", str(sub), "--log-every", "0", *budget]
        if self.final_test:
            a += ["--never-use", self.final_test]
        for k, v in flags.items():
            a += ["--flag", f"{k}={v}"]
        return a

    def run(self, models):
        """models: {label: (variant, flags)}. Fits each on every hold-out and stores its errors there."""
        models = {k: v for k, v in models.items() if k not in self.errors}
        self.models.update(models)
        self.fit_all([(label, h, s) for label in models for h in self.holdouts for s in range(self.seeds)])
        for label in models:
            self.errors[label] = {h: split_error(self.cfg, self.docs[label, h], split_logs(self.work, h)[1])
                                  for h in self.holdouts}

    def fit_all(self, keys, budget=None):
        """keys: (label, hold-out, seed). Keeps the best seed of each (label, hold-out) in self.docs."""
        budget = budget or self.budget
        jobs = []
        for label, h, s in keys:
            variant, flags = self.models[label]
            tag = variant + "".join(f"_{k}-{v}" for k, v in sorted(flags.items()))
            name = f"{tag}__{fit.holdout_tag(h)}__s{s}{'' if budget == self.budget else '_full'}.json"
            jobs.append(((label, h, s), self.argv(variant, flags, h, s, budget), os.path.join(self.fits, name)))
        if not jobs:
            return
        t0, found = time.time(), {}
        with mp.get_context("spawn").Pool(min(self.jobs, len(jobs))) as pool:
            for i, (key, path, error) in enumerate(pool.imap_unordered(_job, jobs), 1):
                if error:
                    pool.terminate()
                    raise SystemExit(f"fit {key} failed:\n{error}")
                found.setdefault(key[:2], []).append(load_params(path))
                if os.isatty(1):
                    print(f"\r    {i}/{len(jobs)} fits, {time.time() - t0:.0f} s ", end="", flush=True)
        if os.isatty(1):
            print("\r" + " " * 40 + "\r", end="")
        self.n_fits += len(jobs)
        for key, docs in found.items():                     # best seed by TRAINING error, never by test error
            self.docs[key] = min(docs, key=lambda d: d["fit"]["best_train_objective"])

    def score(self, label):
        return relative(self.errors[label], self.errors["baseline"], self.drop_weight)

    def mean(self, label, kind):
        v = [e[kind] for e in self.errors[label].values() if e[kind] is not None]
        return float(np.mean(v)) if v else None

    def line(self, label, note=""):
        cells = "  ".join(f"{k} {self.mean(label, k):5.2f}°" for k in ("driven", "drops") if self.mean(label, k) is not None)
        print(f"    {label:26s} {self.score(label):.2f}   ({cells}) {note}", flush=True)

    # ------------------------------------------------------------------------------------------
    def pick_friction(self, effects=()):
        """The simplest friction model within `margin` of the best, with the given drive effects on."""
        flags = {k: v for e in effects for k, v in EFFECTS[e][0].items()}
        names = {f: " +".join((f, *effects)) for f in FRICTION}
        self.run({names[f]: (FRICTION[f][0], flags) for f in FRICTION})
        best = min(self.score(names[f]) for f in FRICTION)
        friction = next(f for f in FRICTION if self.score(names[f]) <= best * (1 + self.margin))
        for f in FRICTION:
            self.line(names[f], "<- simplest close to the best" if f == friction else "")
        return friction

    def select(self):
        print("score = error relative to plain friction on the recordings left out, lower is better\n")
        print("[1/3] friction models")
        self.run({"baseline": (BASELINE, {})})
        friction = self.pick_friction()

        print("[2/3] drive effects")
        left = [e for e in EFFECTS if not (e == "off" and not any(l.is_drop for l in self.work))
                and not (e == "scale" and all(self.cfg.session_r(l.session) is None for l in self.work))]
        effects = []
        while left:
            label = " +".join((friction, *effects))
            flags = {k: v for e in effects for k, v in EFFECTS[e][0].items()}
            trial = {e: f"{label} +{e}" for e in left}
            self.run({trial[e]: (FRICTION[friction][0], {**flags, **EFFECTS[e][0]}) for e in left})
            best = min(left, key=lambda e: self.score(trial[e]))
            keep = self.score(trial[best]) < self.score(label) * (1 - self.margin)
            for e in left:
                self.line(trial[e], "<- kept" if keep and e == best else "")
            if not keep:
                break
            effects.append(best)
            left.remove(best)
        if effects:                                         # they can change which friction terms matter
            print(f"    friction models again, with {' and '.join(effects)}:")
            friction = self.pick_friction(effects)
        self.friction, self.effects = friction, effects
        self.label = " +".join((friction, *effects))
        print(f"    chosen: {self.label}")
        return self.label

    def final(self):
        """Fit the winner (and the baseline, for comparison) to everything. This is the model people will
        use, so it gets a full search with extra restarts, even with --quick."""
        seeds = range(3 if self.quick else max(5, self.seeds))
        self.fit_all([(self.label, "none", s) for s in seeds] + [("baseline", "none", s) for s in range(self.seeds)],
                     self.full)
        doc, base, out = self.docs[self.label, "none"], self.docs["baseline", "none"], {}
        if self.final_test:
            hidden = parse_holdout(self.final_test)
            t = [l for l in self.logs if hidden(l) and not l.exclude and not l.bifurcation]
            out = dict(n=len(t), baseline=split_error(self.cfg, self.with_bench_values(base, t), t),
                       chosen=split_error(self.cfg, self.with_bench_values(doc, t), t))
            out["score"] = relative({"t": out["chosen"]}, {"t": out["baseline"]}, self.drop_weight)
        return doc, out

    def with_bench_values(self, doc, logs):
        """A mounting the fit never saw has its own encoder zero, and a new date its own torque scale.
        Those describe the bench, so they are calibrated with the motor frozen, as in the hold-outs."""
        space = space_for_params(self.cfg, doc, logs)
        missing = [d.name for d in space.free_defs if d.kind in ("delta", "r", "s") and d.name not in doc["values"]]
        if not missing:
            return doc
        values = {**{d.name: d.value for d in space.defs}, **doc["values"]}
        found = fit.calibrate_nuisance(space, values, missing, logs, self.cfg["dt"], 1, 1.0, 0)
        return {**doc, "values": {**doc["values"], **found}}

    def spread(self, name):
        """Range of one parameter over the hold-out fits: how well the recordings pin it down."""
        v = [self.docs[self.label, h]["values"].get(name) for h in self.holdouts]
        v = [x for x in v if x is not None]
        return (min(v), max(v)) if v else (None, None)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="actubench identify", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--motor", required=True)
    ap.add_argument("--quick", action="store_true", help="one seed and a small search: for a first look only")
    ap.add_argument("--seeds", type=int, default=2, help="random restarts per fit")
    ap.add_argument("--jobs", type=int, default=None, help="parallel fits (default: cores - 1)")
    ap.add_argument("--holdouts", nargs="+", default=None, help="e.g. config:0.5@0.1 length:0.2 kp:25")
    ap.add_argument("--final-test", default=None, metavar="SPEC",
                    help="recordings that no fit and no decision may use, scored once at the end")
    ap.add_argument("--margin", type=float, default=0.03, help="improvement needed to accept a more complex model")
    ap.add_argument("--drop-weight", type=float, default=0.5, help="0 = judge driven motion only, 1 = drops only")
    ap.add_argument("--out", default=None, help="default: models/<motor>.json")
    a = ap.parse_args(argv)
    if not 0 <= a.drop_weight <= 1:
        raise SystemExit("--drop-weight must be between 0 and 1")
    t0 = time.time()
    idf = Identifier(a.motor, a.seeds, a.jobs, a.quick, a.holdouts, a.final_test, a.margin, a.drop_weight)
    print(f"{idf.cfg.motor}: {len(idf.work)} recordings, left out in turn: {', '.join(idf.holdouts)}")
    idf.select()
    print("[3/3] the chosen model, fitted to all recordings")
    doc, final = idf.final()

    doc = {k: v for k, v in doc.items() if k != "history"}
    doc["fit"] = {k: doc["fit"][k] for k in ("holdout", "seed", "popsize", "generations", "best_train_objective", "n_train")}
    doc["identify"] = dict(friction=idf.friction, effects=idf.effects, score=idf.score(idf.label), quick=a.quick,
                           drop_weight=a.drop_weight, final_test=a.final_test, final=final,
                           left_out_plain=idf.errors["baseline"], left_out_chosen=idf.errors[idf.label],
                           spread={n: idf.spread(n) for n in doc["free"]})
    out = a.out or os.path.join(WORKSPACE, "models", f"{idf.cfg.motor}.json")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    if os.path.exists(out):
        shutil.copy(out, out[:-5] + ".previous.json")
        print(f"    the old {os.path.basename(out)} is kept as {os.path.basename(out)[:-5]}.previous.json")
    with open(out, "w") as f:
        json.dump(doc, f, indent=1)
    from .report import write_report
    rep = write_report(idf, doc, final)
    for kind, what in (("driven", "while driving"), ("drops", "in free drops")):
        if idf.mean("baseline", kind) is not None:
            print(f"error on recordings left out, {what}: plain friction {idf.mean('baseline', kind):.2f}°, "
                  f"chosen model {idf.mean(idf.label, kind):.2f}°")
    if final:
        print(f"never-used recordings ({a.final_test}): {final['score']:.2f} of the plain model's error")
    if idf.score(idf.label) > 1 - a.margin:
        print("Plain friction is as good as anything tried here. See the report for what that means.")
    print(f"{idf.n_fits} fits, {(time.time() - t0) / 60:.1f} min\nmodel:  {out}\nreport: {rep}")
    return out


if __name__ == "__main__":
    main()
