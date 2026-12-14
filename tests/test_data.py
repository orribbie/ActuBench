"""Data layer: log counts per motor / session / mounting, the resampling grid, and the default
rules that pick up logs from a date the config has never seen.

    python tests/test_data.py
"""
import glob
import os
import shutil
import tempfile

import numpy as np

import _common  # noqa: F401  (sys.path)
from _common import Checker

from actubench.config import load_config
from actubench.data import load_logs, summarize_counts

EXPECTED = {
    "rs03": dict(n=118, sessions={"2026-09-08": 118},
                 mounts={"2026-09-08_L100_a21.2g": 118}),
    "el05": dict(n=80, sessions={"2026-09-07": 80},
                 mounts={"2026-09-07_L75_a14.6g": 80}),
    "rs06": dict(n=172, sessions={"2026-09-08": 94, "2026-09-24": 78},
                 mounts={"2026-09-08_L100_a28.2g": 94, "2026-09-24_L100_a18.4g": 29,
                         "2026-09-24_L200_a32.8g": 49}),
}


def main():
    ck = Checker("test_data")
    for motor, exp in EXPECTED.items():
        cfg = load_config(motor)
        logs = load_logs(cfg)
        c = summarize_counts(logs, cfg["deploy_kp"])
        print(f"{motor}: {c['n_logs']} logs; sessions {c['sessions']}")
        for m, n in c["mounts"].items():
            print(f"    mounting {m:26s} {n:4d} logs, tip masses {c['mount_masses'][m]}")
        print(f"    drops {c['drops']}, deploy (kp>=100) {c['deploy_logs']}, "
              f"bifurcation {len(c['bifurcation'])}, excluded {len(c['excluded'])}")
        ck.check(f"{motor} log count {exp['n']}", c["n_logs"] == exp["n"], str(c["n_logs"]))
        ck.check(f"{motor} sessions", c["sessions"] == exp["sessions"], str(c["sessions"]))
        ck.check(f"{motor} mountings", c["mounts"] == exp["mounts"], str(c["mounts"]))
        ck.check(f"{motor} every bifurcation entry matches a log",
                 len(c["bifurcation"]) == len(cfg["bifurcation"]),
                 f"{len(c['bifurcation'])}/{len(cfg['bifurcation'])}")
        ck.check(f"{motor} uniform 4 ms grid",
                 all(np.allclose(np.diff(l.t), cfg["dt"]) for l in logs))

    # Default rules for a new, unknown date: new session (free scale), new mounting.
    cfg = load_config("rs06")
    src = sorted(glob.glob(os.path.join(cfg["data_dir"], "2026-09-24_*.json*")))[:2]
    tmp = tempfile.mkdtemp(prefix="actubench_newdata_")
    try:
        for i, p in enumerate(src):
            base = os.path.basename(p).replace("2026-09-24", "2027-01-15")
            shutil.copy(p, os.path.join(tmp, base))
        new = load_logs(cfg, data_dir=tmp)
        sess = {l.session for l in new}
        mounts = {l.mount for l in new}
        print(f"new-date logs -> sessions {sess}, mounts {mounts}, "
              f"config r for the new session: {cfg.session_r('2027-01-15')}")
        ck.check("unknown date -> its own session", sess == {"2027-01-15"})
        ck.check("unknown date -> mounting id (date, L, arm_mass)",
                 all(m.startswith("2027-01-15_L") for m in mounts))
        ck.check("unknown session has no fixed scale (-> fitted)",
                 cfg.session_r("2027-01-15") is None)
        from actubench.model import ParamSpace
        sp = ParamSpace(cfg, "A3", new)
        ck.check("A3 frees r[2027-01-15] for the unknown session",
                 sp.byname["r[2027-01-15]"].free)
    finally:
        shutil.rmtree(tmp)
    ck.finish()


if __name__ == "__main__":
    main()
