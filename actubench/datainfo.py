"""Print what the data layer sees for a motor: counts per session / mounting / configuration,
torque scale per session, bifurcation and excluded logs. Use it after dropping new logs in.

    python -m actubench.datainfo --motor rs06 [--list]
"""

from __future__ import annotations

import argparse
from collections import Counter

from .config import load_config
from .data import load_logs, summarize_counts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--motor", required=True)
    ap.add_argument("--list", action="store_true", help="one line per log")
    a = ap.parse_args(argv)
    cfg = load_config(a.motor)
    logs = load_logs(cfg)
    c = summarize_counts(logs, cfg["deploy_kp"])
    print(f"motor {cfg.motor}: {c['n_logs']} logs in {cfg['data_dir']} "
          f"({c['drops']} lift_and_drop, {c['deploy_logs']} with kp >= {cfg['deploy_kp']:g})")
    print("sessions:")
    for s, n in c["sessions"].items():
        K = cfg.session_K(s)
        r = cfg.session_r(s)
        tag = f"K={K:g} r=1/K={r:.4f}" if K else ("r=%.4f (config)" % r if r else
                                                   "NO K IN CONFIG -> torque scale fitted")
        print(f"  {s:12s} {n:4d} logs   {tag}")
    print("mountings (session_L<mm>_a<arm g>):")
    for m, n in c["mounts"].items():
        print(f"  {m:28s} {n:4d} logs   tip masses {c['mount_masses'][m]}")
    cfgs = Counter((l.mount, l.mass) for l in logs)
    print("configurations (mounting, mass): " + ", ".join(f"{m}|{k:g}:{n}" for (m, k), n in sorted(cfgs.items())))
    print(f"bifurcation logs (excluded from MAE by default): {c['bifurcation']}")
    missing = [k for k in cfg["bifurcation"] if not any(l.name.startswith(k) for l in logs)]
    if missing:
        print(f"  WARNING bifurcation entries with no matching log: {missing}")
    print(f"excluded logs: {c['excluded']}")
    if a.list:
        for l in logs:
            print(f"  {l.name:60s} {l.session} {l.mount:26s} kp={l.kp:g} kd={l.kd:g} "
                  f"T={len(l.t)} {'BIF:' + l.bifurcation if l.bifurcation else ''}"
                  f"{'EXCL:' + l.exclude if l.exclude else ''}")
    return c


if __name__ == "__main__":
    main()
