"""Look for problems in the recordings before spending time on a fit.

    actubench check --motor mymotor

Catches wrong signs and units, slow or gappy logging, torque clipping, missing loads, and drops that
are too close to call. Exits with an error when something would ruin the fit.
"""

from __future__ import annotations

import argparse
import collections
import gzip
import json

import numpy as np

from .config import load_config, update_config_file
from .data import load_logs, outcome

G = 9.80665


def raw_times(path):
    with (gzip.open if path.endswith(".gz") else open)(path, "rt") as f:
        return np.array([e["timestamp"] for e in json.load(f)["entries"]])


def torque_ratio(logs, cfg):
    """Commanded torque over gravity torque, from all driven motion at once. Inertia and friction are
    fitted alongside, so they don't disturb it. None when the loads are too light to tell."""
    rows, rhs, power = [], [], 0.0
    for l in logs:
        g = (l.mass + l.arm_mass / 2) * G * l.length
        w = np.ones(9) / 9
        q, dq = np.convolve(l.q, w, "same"), np.gradient(np.convolve(l.q, w, "same"), cfg["dt"])
        acc = np.gradient(dq, cfg["dt"])
        u = np.convolve(np.clip(l.kp * (l.goal - l.q) - l.kd * l.dq, -cfg["tau_fw_max"], cfg["tau_fw_max"]), w, "same")
        ok = l.te & (np.abs(dq) > 0.1)
        ok[:60] = ok[-20:] = False
        if l.is_drop or l.kp > 60 or ok.sum() < 50:         # high gains turn encoder noise into torque
            continue
        Jg = (l.mass + l.arm_mass / 3) * l.length ** 2 + l.tip_inertia
        one = np.ones(ok.sum())
        rows.append(np.column_stack([g * np.sin(q[ok]) + Jg * acc[ok], acc[ok], np.sign(dq[ok]), dq[ok],
                                     (l.mass + l.arm_mass) * np.sign(dq[ok]), one]))
        rhs.append(u[ok])
        power = max(power, g)
    if not rows or power < 0.005 * cfg["tau_fw_max"]:
        return None
    return float(np.linalg.lstsq(np.vstack(rows), np.concatenate(rhs), rcond=None)[0][0])


def check(cfg):
    """Returns (errors, warnings, notes, too-close-to-call drops)."""
    logs = [l for l in load_logs(cfg) if not l.exclude]
    err, warn, note = [], [], []
    drops = [l for l in logs if l.is_drop]
    masses, lengths = sorted({l.mass for l in logs}), sorted({l.length for l in logs})
    note.append(f"{len(logs)} recordings, weights {masses} kg, arms {[round(x * 1000) for x in lengths]} mm, "
                f"kp {sorted({l.kp for l in logs})}")

    # --- is the physics the right way round, and in the right units? ---
    ratio = torque_ratio(logs, cfg)
    if ratio is not None:
        note.append(f"commanded torque is {ratio:.2f} x what gravity and the weights need (0.6 to 1.2 is usual)")
        if ratio < 0:
            err.append("the motor appears to push the wrong way. Angle 0 must be hanging down, and positive "
                       "torque must increase the angle")
        elif not 0.4 < ratio < 2.0:
            err.append("commanded torque doesn't match the weights. Check that kp and kd are in N.m/rad at the "
                       "output shaft, angles are in radians, and weights and lengths are right")
    up = [l for l in drops if l.release_index() and outcome(l.q, l.free_segment(), 10) == "fell"
          and abs(l.q[-1]) > abs(l.q[l.release_index()]) + 0.2]
    if up:
        err.append(f"{len(up)} released arms moved away from the bottom (e.g. {up[0].name}): angle 0 is not straight down")
    big = [l for l in logs if np.abs(l.q).max() > 4]
    if big:
        err.append(f"{len(big)} recordings have angles beyond 4 rad (e.g. {big[0].name}): degrees, or a lost turn?")

    # --- is the logging good enough? ---
    slow, gaps = [], []
    for l in logs:
        t = raw_times(l.path)
        d = np.diff(t)
        if np.median(d) > 1.5 * cfg["dt"]:
            slow.append((l.name, 1 / np.median(d)))
        if d.max() > 10 * cfg["dt"]:
            gaps.append((l.name, d.max()))
    if slow:
        err.append(f"{len(slow)} recordings are slower than the config's rate of {1 / cfg['dt']:.0f} Hz (e.g. "
                   f"{slow[0][0]} at {slow[0][1]:.0f} Hz). Record faster or set \"dt\" in the config")
    if gaps:
        warn.append(f"{len(gaps)} recordings have a gap over {10 * cfg['dt'] * 1000:.0f} ms (worst "
                    f"{max(g[1] for g in gaps) * 1000:.0f} ms)")
    clipped = []
    for l in logs:
        u = np.abs(l.kp * (l.goal - l.q) - l.kd * l.dq)[l.te]
        if len(u) and (u > 0.98 * cfg["tau_fw_max"]).mean() > 0.02:
            clipped.append(l.name)
    if clipped:
        warn.append(f"{len(clipped)} recordings hit the torque limit (e.g. {clipped[0]}). Lower the gains or the load")

    # --- is there enough variety? ---
    if len(masses) < 3:
        warn.append("fewer than three weights: load-dependent friction can't be tested properly")
    if len(lengths) < 2:
        note.append("one arm length: the fit can't tell bearing load from torque, so treat heavier loads with care")
    if not drops:
        warn.append("no lift_and_drop recordings: friction with the motor off, and breakaway, will be poorly known")
    if len({l.kp for l in logs}) < 2:
        warn.append("only one kp: record two or more, so the controller and friction can be told apart")
    unknown = sorted({l.session for l in logs if cfg.session_r(l.session) is None})
    if unknown:
        warn.append(f"no torque scale for {unknown}: it will be fitted, which is less certain. "
                    "Record slow sweeps and run `actubench scale --write`")

    # --- drops that could go either way ---
    groups = collections.defaultdict(list)
    for l in drops:
        groups[l.mount, l.mass].append((l, outcome(l.q, l.free_segment(), cfg["stuck_threshold_deg"])))
    close = []
    for (mount, mass), v in groups.items():
        if len({o for _, o in v}) > 1 and not any(l.bifurcation for l, _ in v):     # not dealt with yet
            close += v
    return err, warn, note, close


def main(argv=None):
    ap = argparse.ArgumentParser(prog="actubench check", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--motor", required=True)
    ap.add_argument("--mark-close-drops", action="store_true",
                    help="list the too-close-to-call drops in the config, which keeps them out of the fit")
    a = ap.parse_args(argv)
    cfg = load_config(a.motor)
    err, warn, note, close = check(cfg)
    for tag, items in (("", note), ("WARNING: ", warn), ("ERROR: ", err)):
        for x in items:
            print(tag + x)
    if close:
        print("Same drop, different outcome. Gravity was about equal to breakaway friction, so chance decided:")
        for l, o in close:
            print(f"  {l.name}: {o}")
        if a.mark_close_drops:
            update_config_file(cfg["config_path"], lambda c: c.setdefault("bifurcation", {}).update(
                {l.name: o for l, o in close}))
            print("marked in the config; they are scored separately and not fitted")
        else:
            print("Consider leaving them out with --mark-close-drops")
    print("\n" + ("Fix the errors before fitting." if err else f"Ready. Next: actubench identify --motor {cfg.motor}"))
    if err:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
