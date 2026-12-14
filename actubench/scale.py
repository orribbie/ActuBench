"""Measure the torque scale and the zero from slow sweeps. No torque sensor needed.

    actubench scale --motor mymotor            # show the result
    actubench scale --motor mymotor --write    # and store it in the config

The drive is asked for kp * (goal - angle) - kd * speed, so the commanded torque is known. During a
slow sweep that torque has to carry gravity plus friction. Friction changes sign with the direction,
so averaging the up and down passes at each angle leaves gravity, which is known from the weights.
True gravity torque over commanded torque is the scale.
"""

from __future__ import annotations

import argparse
import collections
import glob
import gzip
import json
import os

import numpy as np

from .config import load_config, update_config_file

G_ACC = 9.80665


def analyze(raw: dict, bins: int = 25) -> dict:
    e = raw["entries"]
    q, dq, goal = (np.array([x[k] for x in e], float) for k in ("position", "speed", "goal_position"))
    u = raw["kp"] * (goal - q) - raw["kd"] * dq
    up = np.gradient(goal) > 0
    edges = np.linspace(*np.percentile(q, [2, 98]), bins + 1)
    ib = np.digitize(q, edges) - 1
    c, g, f = [], [], []
    for i in range(bins):
        a, b = (ib == i) & up, (ib == i) & ~up
        if a.sum() >= 5 and b.sum() >= 5:
            c.append((edges[i] + edges[i + 1]) / 2)
            g.append((u[a].mean() + u[b].mean()) / 2)
            f.append((u[a].mean() - u[b].mean()) / 2)
    if len(c) < 8:
        raise ValueError("the sweep does not cover enough angles in both directions")
    c, g = np.array(c), np.array(g)
    X = np.column_stack([np.sin(c), np.cos(c), np.ones_like(c)])
    (A, B, off), *_ = np.linalg.lstsq(X, g, rcond=None)
    amp = float(np.hypot(A, B))
    true = (raw["mass"] + raw["arm_mass"] / 2) * G_ACC * raw["length"]
    return dict(scale=true / amp, bottom=float(np.arctan2(-B, A)), gravity=true, commanded=amp,
                friction=float(np.mean(f)), bias=float(off), rms=float(np.std(g - X @ [A, B, off])),
                restoring=bool(A > 0))


def load_sweeps(cfg):
    out = []
    for p in sorted(glob.glob(os.path.join(cfg["data_dir"], "sweeps", "*.json*"))):
        with (gzip.open if p.endswith(".gz") else open)(p, "rt") as f:
            out.append((os.path.basename(p), json.load(f)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="actubench scale", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--motor", required=True)
    ap.add_argument("--write", action="store_true", help="store each date's scale in the config")
    a = ap.parse_args(argv)
    cfg = load_config(a.motor)
    sweeps = load_sweeps(cfg)
    if not sweeps:
        raise SystemExit(f"no sweeps in {cfg['data_dir']}/sweeps. Record one with: actubench record --sweep ...")
    print(f"{'sweep':46s} {'scale':>7s} {'zero':>8s} {'friction':>9s} {'gravity/friction':>17s}")
    by_date = collections.defaultdict(list)
    for name, raw in sweeps:
        r = analyze(raw)
        ratio = r["commanded"] / max(abs(r["friction"]), 1e-9)
        note = ""
        if not r["restoring"]:
            note = "  WRONG SIGN: the arm was upside down, or angle and torque have opposite signs. Ignored"
        elif ratio < 2:
            note = "  too light: use more weight. Ignored"
        else:
            by_date[cfg.session_of_date(name[:10])].append(r["scale"])
        print(f"{name.split('.json')[0][:46]:46s} {r['scale']:7.3f} {r['bottom'] + raw.get('zero', 0.0):+8.4f} "
              f"{r['friction']:9.3f} {ratio:17.1f}{note}")
    print("\nzero = encoder reading with the arm hanging, for `actubench record --zero`")
    found = {}
    for d, s in by_date.items():
        spread = (max(s) - min(s)) / np.mean(s) * 100
        print(f"{d}: true torque is {np.mean(s):.3f} x commanded ({len(s)} sweeps, spread {spread:.1f}%)")
        found[d] = float(np.mean(s))
        if len(s) < 3 or spread > 5:
            print("  Aim for three or more sweeps, with different weights, that agree within 5%.")
    if a.write and found:
        def edit(c):
            for d, r in found.items():
                c.setdefault("sessions", {}).setdefault(d, {}).pop("K", None)
                c["sessions"][d]["r"] = round(r, 4)
        update_config_file(cfg["config_path"], edit)
        print(f"stored in {cfg['config_path']}")
    return found


if __name__ == "__main__":
    main()
