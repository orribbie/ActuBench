"""Recompute every number in the README from the bundled logs and held-out fits (about 1 minute).

    python scripts/reproduce_results.py            # print the tables, write docs/results.json

Each file in models/heldout/ was fitted WITHOUT the logs it is scored on here. The score is the
mean over those logs of the mean absolute angle error, in degrees, over the whole 6 s log.
"""
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from actubench.config import load_config                    # noqa: E402
from actubench.data import load_logs, split_logs            # noqa: E402
from actubench.evaluate import simulate_params              # noqa: E402
from actubench.model import load_params                     # noqa: E402

LOADS = ["0", "0.247", "0.474", "0.927", "2.29"]
EL05_LOADS = ["0", "0.13", "0.244", "0.584"]


def per_log_error(cfg, doc, logs):
    q, _ = simulate_params(cfg, doc, logs)
    return np.array([np.degrees(np.mean(np.abs(q[:len(l.t), i] - l.q))) for i, l in enumerate(logs)])


def score_heldout():
    """{(motor, variant, test): [(error, driven, drops), ...one per seed]}"""
    out = defaultdict(list)
    cfgs = {m: load_config(m) for m in ("rs03", "rs06", "el05")}
    data = {m: load_logs(c) for m, c in cfgs.items()}
    hdir = os.path.join(ROOT, "models", "heldout")
    for fn in sorted(os.listdir(hdir)):
        motor, variant, test = re.match(r"([a-z]+\d+)_(\w+?)_(.+)_s\d+\.json", fn).groups()
        doc = load_params(os.path.join(hdir, fn))
        _, held, _, _ = split_logs(data[motor], doc["fit"]["holdout"])
        e = per_log_error(cfgs[motor], doc, held)
        drop = np.array([l.is_drop for l in held])
        out[motor, variant, test].append((e.mean(), e[~drop].mean(), e[drop].mean()))
    return out, cfgs, data


def main():
    out, cfgs, data = score_heldout()
    mean = lambda k: np.mean([v[0] for v in out[k]])                              # noqa: E731
    res = {"heldout": {" ".join(k): dict(error_deg=round(float(mean(k)), 4),
                                         driven_deg=round(float(np.mean([v[1] for v in vs])), 4),
                                         drops_deg=round(float(np.mean([v[2] for v in vs])), 4),
                                         seed_min=round(float(min(v[0] for v in vs)), 4),
                                         seed_max=round(float(max(v[0] for v in vs)), 4),
                                         seeds=len(vs))
                       for k, vs in sorted(out.items())}}

    print("\nHeld-out error, degrees (mean over seeds)")
    print(f"{'test':44s} {'BAM-style':>10s} {'ActuBench':>10s}")
    loco = {v: float(np.mean([mean(("rs03", v, f"load{c}")) for c in LOADS]))
            for v in ("A0", "A2", "A3", "A5")}
    res["rs03_each_load_mean"] = {k: round(v, 4) for k, v in loco.items()}
    print(f"{'RS03, each load held out in turn (mean of 5)':44s} {loco['A0']:10.2f} {loco['A5']:10.2f}")
    el05 = {v: float(np.mean([mean(("el05", v, f"load{c}")) for c in EL05_LOADS]))
            for v in ("A0", "A2", "A7", "A3")}
    res["el05_each_load_mean"] = {k: round(v, 4) for k, v in el05.items()}
    for motor, v, test, label in (("rs03", "A5", "kp25", "RS03, kp 25 logs held out"),
                                  ("rs06", "A6", "arm200mm", "RS06, fit on 100 mm arm, tested on 200 mm"),
                                  ("rs06", "A6", "load0.927_arm200mm", "RS06, 0.927 kg at 200 mm held out"),
                                  ("el05", "A7", "kp25", "EL05, kp 25 logs held out")):
        print(f"{label:44s} {mean((motor, 'A0', test)):10.2f} {mean((motor, v, test)):10.2f}")
    print(f"{'EL05, each load held out in turn (mean of 4)':44s} {el05['A0']:10.2f} {el05['A7']:10.2f}")

    print("\nWhat each ingredient buys")
    print("  RS03 (each load held out): " + "  ->  ".join(f"{v} {loco[v]:.2f}" for v in loco))
    print("  RS06 (200 mm held out):    " + "  ->  ".join(
        f"{v} {mean(('rs06', v, 'arm200mm')):.2f}" for v in ("A0", "A1", "A3", "A4L", "A6")))
    print("  EL05 (each load held out): " + ",  ".join(f"{v} {el05[v]:.2f}" for v in el05))

    print("\nReleased models on all logs they were fitted to (in-sample)")
    for motor in ("rs03", "rs06", "el05"):
        doc = load_params(os.path.join(ROOT, "models", f"{motor}.json"))
        logs, _, bif, _ = split_logs(data[motor], "none")
        e = per_log_error(cfgs[motor], doc, logs)
        drop = np.array([l.is_drop for l in logs])
        res[f"{motor}_all_data"] = dict(logs=len(logs), left_out=len(bif), error_deg=round(float(e.mean()), 4),
                                        median_deg=round(float(np.median(e)), 4),
                                        driven_deg=round(float(e[~drop].mean()), 4),
                                        drops_deg=round(float(e[drop].mean()), 4))
        print(f"  {motor}: {res[f'{motor}_all_data']}")
    with open(os.path.join(ROOT, "docs", "results.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
