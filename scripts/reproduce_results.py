"""Recompute every number in the README and docs/results.md from the recordings and the bundled fits.

    python scripts/reproduce_results.py

Each fit in models/heldout was made without the recordings it is scored on. Where a fit was repeated
with several random seeds, the one with the lowest training error counts, so the recordings left out
never pick the seed. Writes docs/results.json. Takes about 15 seconds.
"""
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from actubench.config import load_config                     # noqa: E402
from actubench.data import load_logs, split_logs             # noqa: E402
from actubench.identify import per_log, relative             # noqa: E402
from actubench.model import load_params                      # noqa: E402

MOTORS = {"rs03": "A5", "rs06": "A6", "el05": "A7"}          # motor: released variant
LOADS = {"rs03": ["load0", "load0.247", "load0.474", "load0.927", "load2.29"],
         "rs06": ["load0_arm100mm", "load0.247_arm100mm", "load0.474_arm100mm", "load0.927_arm100mm",
                  "load2.29_arm100mm", "load0.927_arm200mm", "load1.143_arm200mm", "load2.29_arm200mm"],
         "el05": ["load0", "load0.13", "load0.244", "load0.584"]}
HEADLINE = [("RS03, each of 5 loads left out in turn", "rs03", LOADS["rs03"]),
            ("RS06, each of 8 loads left out in turn", "rs06", LOADS["rs06"]),
            ("RS06, the whole 200 mm arm left out", "rs06", ["arm200mm"]),
            ("EL05, each of 4 loads left out in turn", "el05", LOADS["el05"])]


def errors(cfg, doc, logs):
    e, drop = per_log(cfg, doc, logs), np.array([l.is_drop for l in logs])
    mean = lambda x: round(float(x.mean()), 4) if len(x) else None                  # noqa: E731
    return dict(all=mean(e), driven=mean(e[~drop]), drops=mean(e[drop]), n=len(logs))


def main():
    cfgs = {m: load_config(m) for m in MOTORS}
    data = {m: load_logs(c) for m, c in cfgs.items()}
    folder, best = os.path.join(ROOT, "models", "heldout"), {}
    for fn in sorted(os.listdir(folder)):
        motor, variant, test, _ = re.match(r"([a-z]+\d+)_(\w+?)_(.+)_s(\d+)\.json", fn).groups()
        doc = load_params(os.path.join(folder, fn))
        key = motor, variant, test
        if key not in best or doc["fit"]["best_train_objective"] < best[key]["fit"]["best_train_objective"]:
            best[key] = doc
    E = defaultdict(dict)
    for (m, v, test), doc in best.items():
        E[m, v][test] = errors(cfgs[m], doc, split_logs(data[m], doc["fit"]["holdout"])[1])

    def mean(m, v, tests, kind):
        x = [E[m, v][t][kind] for t in tests if E[m, v][t][kind] is not None]
        return float(np.mean(x))

    def score(m, v, tests):
        return relative({t: E[m, v][t] for t in tests}, {t: E[m, "A0"][t] for t in tests})

    res = {"heldout": {f"{m} {v} {t}": e for (m, v), d in sorted(E.items()) for t, e in sorted(d.items())}}
    print("Average angle error on recordings left out of the fit, degrees\n")
    print(f"{'':42s}{'motor driving':>20s}{'free drops':>20s}{'overall':>10s}")
    print(f"{'':42s}{'plain  ActuBench':>20s}{'plain  ActuBench':>20s}")
    res["headline"] = {}
    for label, m, tests in HEADLINE:
        v = MOTORS[m]
        r = {k: [round(mean(m, x, tests, k), 4) for x in ("A0", v)] for k in ("driven", "drops", "all")}
        r["score"] = round(score(m, v, tests), 4)
        res["headline"][label] = r
        print(f"{label:42s}{r['driven'][0]:10.2f}{r['driven'][1]:10.2f}{r['drops'][0]:10.2f}{r['drops'][1]:10.2f}"
              f"{(r['score'] - 1) * 100:+9.0f}%")
    print("\noverall = error relative to plain friction, driving and drops counted equally")

    print("\nWhat each friction term does (overall, relative to plain friction)")
    res["terms"] = {}
    for name, tests, variants in (("rs03", LOADS["rs03"], ("A0", "A2", "A3", "A5")),
                                  ("rs06", LOADS["rs06"], ("A0", "A1", "A3", "A4L", "A6")),
                                  ("rs06, new arm", ["arm200mm"], ("A0", "A1", "A3", "A4L", "A6")),
                                  ("el05", LOADS["el05"], ("A0", "A2", "A3", "A7"))):
        m = name[:4]
        res["terms"][name] = {v: dict(score=round(score(m, v, tests), 4),
                                   **{k: round(mean(m, v, tests, k), 4) for k in ("driven", "drops", "all")}) for v in variants}
        print(f"  {name}: " + ", ".join(f"{v} {d['score']:.2f}" for v, d in res["terms"][name].items()))

    print("\nReleased models on the recordings they were fitted to")
    for m in MOTORS:
        logs, _, close, _ = split_logs(data[m], "none")
        res[f"{m}_all_data"] = dict(errors(cfgs[m], load_params(os.path.join(ROOT, "models", f"{m}.json")), logs),
                                    left_out=len(close))
        print(f"  {m}: {res[f'{m}_all_data']}")
    with open(os.path.join(ROOT, "docs", "results.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
