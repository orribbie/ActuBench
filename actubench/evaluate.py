"""Evaluate a params file on the bench logs: per-log CSV + summary JSON (+ optional plots).

    python -m actubench.evaluate --motor rs03 --params out/rs03/rs03_A3_none_s0.json
    python -m actubench.evaluate --motor rs03 --params path/to/bam/m1.json
    python -m actubench.evaluate --motor rs03 --params path/to/rs03kd_m1.json --as-A0

A params file is either an actubench file (format actubench-params-v1, scored with the new simulator)
or a BAM params file (keys 'model' + 'actuator', scored with the BAM-compat simulator). With
--as-A0, an m1 BAM file is mapped onto the new model's A0 variant instead.

Metrics (per-log position MAE in degrees, averaged over logs):
  overall      train + test logs (the MAE set: bifurcation and excluded logs are not in it)
  driven       logs whose trajectory is not lift_and_drop
  freefall     lift_and_drop logs, whole log (driven lift and free swing)
  free_frames  lift_and_drop logs, only the free-swing frames (torque disabled)
  deploy       driven logs with kp >= deploy_kp (nearly uninformative about friction)
plus train / test, per-configuration, per-kp, per-mounting tables, the stuck/fell classification
of every drop log (bifurcation logs flagged) and the parameter table.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict

import numpy as np

from . import compat, sim
from .config import load_config
from .data import Batch, load_logs, outcome, parse_holdout
from .model import (ParamSpace, derived, is_bam_params, load_params, space_for_params)


def _m(x):
    x = [v for v in x if v is not None and np.isfinite(v)]
    return float(np.mean(x)) if x else None


def score_logs(cfg, logs, qsim: np.ndarray, is_test, include_bifurcation=False):
    """Per-log rows + summary dict from simulated trajectories qsim (T, N)."""
    thr = cfg["stuck_threshold_deg"]
    deploy_kp = cfg["deploy_kp"]
    rows = []
    for j, l in enumerate(logs):
        n = len(l.t)
        qs = qsim[:n, j]
        e = np.degrees(np.abs(qs - l.q))
        drv = l.te[:n]
        seg = l.free_segment() if l.is_drop else None
        if l.exclude:
            split = "excluded"
        elif l.bifurcation and not include_bifurcation:
            split = "bifurcation"
        else:
            split = "test" if is_test(l) else "train"
        rows.append(dict(
            name=l.name, session=l.session, mount=l.mount, mass=l.mass, length=l.length,
            kp=l.kp, kd=l.kd, trajectory=l.trajectory, split=split,
            mae=float(e.mean()),
            mae_driven_frames=float(e[drv].mean()) if drv.any() else None,
            mae_free_frames=float(e[~drv].mean()) if (~drv).any() else None,
            outcome_measured=outcome(l.q, seg, thr) if seg else "",
            outcome_sim=outcome(qs, seg, thr) if seg else "",
            outcome_expected=l.bifurcation,
            deploy=l.kp >= deploy_kp))
    return rows, summarize(rows)


def summarize(rows):
    scored = [r for r in rows if r["split"] in ("train", "test")]

    def sel(pred, key="mae", rs=None):
        return _m([r[key] for r in (rs if rs is not None else scored) if pred(r)])
    drop = lambda r: r["trajectory"] == "lift_and_drop"
    s = dict(
        n_logs=len(rows), n_scored=len(scored),
        n_train=sum(r["split"] == "train" for r in rows),
        n_test=sum(r["split"] == "test" for r in rows),
        n_bifurcation=sum(r["split"] == "bifurcation" for r in rows),
        n_excluded=sum(r["split"] == "excluded" for r in rows),
        overall=sel(lambda r: True),
        median=float(np.median([r["mae"] for r in scored])) if scored else None,
        p90=float(np.percentile([r["mae"] for r in scored], 90)) if scored else None,
        train=sel(lambda r: r["split"] == "train"),
        test=sel(lambda r: r["split"] == "test"),
        driven=sel(lambda r: not drop(r)),
        freefall=sel(drop),
        free_frames=sel(drop, "mae_free_frames"),
        drop_driven_frames=sel(drop, "mae_driven_frames"),
        deploy=sel(lambda r: r["deploy"] and not drop(r)),
        deploy_all=sel(lambda r: r["deploy"]),
        non_deploy_driven=sel(lambda r: not r["deploy"] and not drop(r)),
        test_driven=sel(lambda r: r["split"] == "test" and not drop(r)),
        test_freefall=sel(lambda r: r["split"] == "test" and drop(r)),
        train_driven=sel(lambda r: r["split"] == "train" and not drop(r)),
        train_freefall=sel(lambda r: r["split"] == "train" and drop(r)),
        bifurcation_logs_mae=_m([r["mae"] for r in rows if r["split"] == "bifurcation"]),
        all_logs_mae=_m([r["mae"] for r in rows if r["split"] != "excluded"]),
    )
    # tables
    groups = defaultdict(list)
    for r in scored:
        groups[(r["mount"], r["mass"])].append(r)
    s["by_config"] = [dict(
        mount=k[0], mass=k[1], n=len(v), splits=sorted({r["split"] for r in v}),
        mae=_m([r["mae"] for r in v]),
        driven=_m([r["mae"] for r in v if not drop(r)]),
        freefall=_m([r["mae"] for r in v if drop(r)]),
        free_frames=_m([r["mae_free_frames"] for r in v if drop(r)]))
        for k, v in sorted(groups.items())]
    for key in ("kp", "mount", "session", "trajectory"):
        g = defaultdict(list)
        for r in scored:
            g[r[key]].append(r["mae"])
        s[f"by_{key}"] = {f"{k:g}" if isinstance(k, float) else str(k): _m(v)
                          for k, v in sorted(g.items())}
    # stuck / fell classification
    drops = [r for r in rows if r["outcome_measured"] and r["split"] != "excluded"]
    bif = [r for r in drops if r["outcome_expected"]]
    conf = defaultdict(int)
    for r in drops:
        conf[f"measured_{r['outcome_measured']}->sim_{r['outcome_sim']}"] += 1
    s["classification"] = dict(
        bifurcation=[dict(name=r["name"], expected=r["outcome_expected"],
                          measured=r["outcome_measured"], sim=r["outcome_sim"],
                          correct=r["outcome_sim"] == r["outcome_measured"], mae=r["mae"])
                     for r in bif],
        bifurcation_correct=sum(r["outcome_sim"] == r["outcome_measured"] for r in bif),
        bifurcation_total=len(bif),
        all_drops_correct=sum(r["outcome_sim"] == r["outcome_measured"] for r in drops),
        all_drops_total=len(drops),
        confusion=dict(conf),
        expected_vs_measured_mismatch=[r["name"] for r in bif
                                       if r["outcome_expected"] != r["outcome_measured"]],
    )
    s["worst"] = [dict(name=r["name"], mae=r["mae"], split=r["split"], kp=r["kp"],
                       mass=r["mass"], mount=r["mount"])
                  for r in sorted(rows, key=lambda r: -r["mae"])[:8]]
    return s


def simulate_params(cfg, doc, logs, substeps=None, as_A0=False):
    """Simulate a params document (actubench or BAM) on logs -> (qsim (T,N), info dict)."""
    batch = Batch(logs, cfg["dt"])
    info = {}
    if is_bam_params(doc) and not as_A0:
        _, q = compat.rollout_bam(batch, doc, record=True)
        info["mode"] = f"bam-compat {doc['actuator']}/{doc['model']}"
        info["param_table"] = [dict(name=k, value=v) for k, v in doc.items()
                               if isinstance(v, (int, float))]
        return q, info
    if is_bam_params(doc):
        values = compat.bam_to_A0_values(doc)
        space = ParamSpace(cfg, "A0", logs,
                           flag_overrides={"substeps": substeps} if substeps else None)
        info["mode"] = "new model A0 (from BAM m1 params)"
        info["note"] = f"tau_fw_max={space.tau_max} from config (BAM file max_torque={doc.get('max_torque')})"
    else:
        space = space_for_params(cfg, doc, logs, substeps)
        values = dict(doc["values"])
        info["mode"] = f"new model {doc['variant']}"
    missing = [d.name for d in space.free_defs if d.name not in values]
    if missing:
        info["defaults_used"] = {n: space.byname[n].value for n in missing}
        print(f"[eval] WARNING parameters not in the params file, using config defaults: "
              f"{info['defaults_used']}")
    V = space.population_from_values(values, 1)
    pp = ParamSpace.physical(V, space.bind(logs))
    _, rec = sim.rollout(batch, pp, space.flags, space.tau_max, record=True)
    full = {d.name: float(values.get(d.name, d.value)) for d in space.defs}
    info["param_table"] = space.table(full)
    info["derived"] = derived(full)
    info["flags"] = space.flags
    return rec["q"][:, 0, :], info


def plot_logs(logs, qsim, names, out_dir, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(out_dir, exist_ok=True)
    idx = {l.name: j for j, l in enumerate(logs)}
    for nm in names:
        j = idx[nm]
        l = logs[j]
        n = len(l.t)
        fig, ax = plt.subplots(figsize=(9, 3.2))
        ax.plot(l.t, np.degrees(l.goal), color="0.7", lw=1, label="goal")
        ax.plot(l.t, np.degrees(l.q), color="k", lw=1.2, label="measured")
        ax.plot(l.t, np.degrees(qsim[:n, j]), color="tab:red", lw=1.0, label="model")
        off = ~l.te
        if off.any():
            ax.fill_between(l.t, *ax.get_ylim(), where=off, color="tab:blue", alpha=0.07,
                            label="torque off")
        ax.set_xlabel("t [s]")
        ax.set_ylabel("q [deg]")
        ax.set_title(f"{title} {nm}  MAE {np.degrees(np.abs(qsim[:n, j] - l.q)).mean():.2f} deg",
                     fontsize=9)
        ax.legend(fontsize=7, loc="best")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, nm + ".png"), dpi=90)
        plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--motor", required=True)
    ap.add_argument("--params", required=True, help="actubench params JSON or BAM params JSON")
    ap.add_argument("--as-A0", action="store_true", help="score a BAM m1 file with the new A0 model")
    ap.add_argument("--holdout", default=None,
                    help="split for the train/test columns (default: the one stored in the "
                         "params file, else the config default)")
    ap.add_argument("--include-bifurcation", action="store_true")
    ap.add_argument("--substeps", type=int, default=None)
    ap.add_argument("--out-dir", default=None, help="default: <params dir>/eval")
    ap.add_argument("--tag", default=None, help="output file prefix (default: params basename)")
    ap.add_argument("--plots", type=int, default=0, help="plot the N worst logs + bifurcation logs")
    a = ap.parse_args(argv)

    cfg = load_config(a.motor)
    doc = load_params(a.params)
    logs = [l for l in load_logs(cfg) if not l.exclude]
    holdout = a.holdout
    if holdout is None:
        holdout = doc.get("fit", {}).get("holdout", cfg["default_holdout"]) \
            if not is_bam_params(doc) else cfg["default_holdout"]
    is_test = parse_holdout(holdout)
    qsim, info = simulate_params(cfg, doc, logs, a.substeps, a.as_A0)
    rows, summary = score_logs(cfg, logs, qsim, is_test, a.include_bifurcation)
    summary = dict(params_file=os.path.abspath(a.params), motor=cfg.motor, holdout=holdout,
                   **info, **summary)

    tag = a.tag or os.path.splitext(os.path.basename(a.params))[0] + ("_asA0" if a.as_A0 else "")
    out_dir = a.out_dir or os.path.join(os.path.dirname(os.path.abspath(a.params)), "eval")
    if is_bam_params(doc) and a.out_dir is None:
        from .config import OUT_DIR
        out_dir = os.path.join(OUT_DIR, cfg.motor, "eval_bam")
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, f"{tag}_per_log.csv")
    with open(csv_path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    js_path = os.path.join(out_dir, f"{tag}_summary.json")
    with open(js_path, "w") as f:
        json.dump(summary, f, indent=1, default=float)
    if a.plots:
        worst = [r["name"] for r in sorted(rows, key=lambda r: -r["mae"])[: a.plots]]
        bif = [r["name"] for r in rows if r["outcome_expected"]]
        plot_logs(logs, qsim, list(dict.fromkeys(worst + bif)), os.path.join(out_dir, tag + "_plots"),
                  title=tag)
    keys = ("overall", "median", "train", "test", "driven", "freefall", "free_frames", "deploy",
            "non_deploy_driven", "test_driven", "test_freefall", "bifurcation_logs_mae",
            "all_logs_mae")
    print(f"[eval] {tag} ({info['mode']}, holdout '{holdout}')")
    print("  " + "  ".join(f"{k}={summary[k]:.3f}" if summary[k] is not None else f"{k}=-"
                           for k in keys))
    print(f"  {'configuration (mount | mass)':38s} {'n':>3s} {'split':12s} {'all':>7s} "
          f"{'driven':>7s} {'drops':>7s} {'free-fr':>7s}")
    fmt = lambda x: f"{x:7.3f}" if x is not None else "      -"
    for row in summary["by_config"]:
        print(f"  {row['mount'] + ' | ' + format(row['mass'], 'g'):38s} {row['n']:3d} "
              f"{','.join(row['splits']):12s} {fmt(row['mae'])} {fmt(row['driven'])} "
              f"{fmt(row['freefall'])} {fmt(row['free_frames'])}")
    print("  by session: " + ", ".join(f"{k}={v:.3f}" for k, v in summary["by_session"].items()))
    c = summary["classification"]
    for b in c["bifurcation"]:
        print(f"    bifurcation {b['name'][:40]:40s} measured {b['measured']:5s} sim {b['sim']:5s} "
              f"{'OK' if b['correct'] else 'WRONG'}")
    print(f"  stuck/fell: bifurcation {c['bifurcation_correct']}/{c['bifurcation_total']} correct, "
          f"all drops {c['all_drops_correct']}/{c['all_drops_total']}  {c['confusion']}")
    print("  parameters: " + ", ".join(
        f"{p['name']}={p['value']:.5g}{'' if p.get('free', True) else '(fixed)'}"
        f"{' ' + p['flag'] if p.get('flag') else ''}" for p in info["param_table"]))
    print(f"  wrote {csv_path}\n        {js_path}")
    return summary


if __name__ == "__main__":
    main()
