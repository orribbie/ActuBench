"""Data layer: raw bench logs -> uniform-grid arrays with metadata -> batched arrays.

Raw log format (JSON, optionally gzipped; 250 Hz nominal, jittery timestamps):
    header: mass, arm_mass, length, tip_inertia, kp, kd, vin, motor, trajectory
    entries[]: timestamp, position, speed, load, input_volts, goal_position, torque_enable

Resampling is a bit-exact port of bam/process.py (linear interpolation onto
np.arange(0, t_last, dt), torque_enable thresholded at 0.5 after interpolation), so the arrays
equal what BAM's process.py produces for the same dt.

Only `position`, `speed`, `goal_position` (the setpoint ACTUALLY sent) and `torque_enable` are
used by the model. `load` (reported torque) is kept for plotting only; it is not valid
dynamically and is never fitted.
"""

from __future__ import annotations

import glob
import gzip
import json
import os
import re
from dataclasses import dataclass, field

import numpy as np

from .config import Config

STAMP_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})_(\d{6})")
HEADER_KEYS = ("mass", "arm_mass", "length", "tip_inertia", "kp", "kd", "vin", "motor", "trajectory")
DROP_TRAJ = "lift_and_drop"


# ----------------------------------------------------------------------------------------------
# Resampling
# ----------------------------------------------------------------------------------------------
def resample(entries: list, dt: float) -> dict:
    """Resample raw entries onto t = arange(0, t_last, dt), exactly like bam/process.py.

    bam/process.py walks `frame` forward while t > ts[frame+1] and interpolates (or, for the
    first sample whose raw timestamp is a few us > 0, extrapolates) between frame and frame+1.
    The index below is the closed form of that loop.
    """
    ts = np.array([e["timestamp"] for e in entries], dtype=float)
    t = np.arange(0.0, ts[-1], dt)
    frame = np.minimum(np.searchsorted(ts[1:], t, side="left"), len(ts) - 2)
    t1, t2 = ts[frame], ts[frame + 1]
    out = {"t": t}
    for key, raw_key in (("q", "position"), ("dq", "speed"), ("goal", "goal_position"),
                         ("load", "load"), ("te", "torque_enable")):
        v = np.array([float(e.get(raw_key, 0.0)) for e in entries])
        v1, v2 = v[frame], v[frame + 1]
        out[key] = v1 + (v2 - v1) * (t - t1) / (t2 - t1)     # same operation order as BAM
    out["te"] = out["te"] > 0.5
    return out


# ----------------------------------------------------------------------------------------------
# One log
# ----------------------------------------------------------------------------------------------
@dataclass
class Log:
    name: str                      # file basename without .json
    path: str
    stamp: str                     # "YYYY-MM-DD_HHMMSS" (or the name if it does not parse)
    date: str
    header: dict
    t: np.ndarray
    q: np.ndarray
    dq: np.ndarray
    goal: np.ndarray
    te: np.ndarray                 # bool
    load: np.ndarray
    session: str = ""
    mount: str = ""
    exclude: str = ""              # non-empty = hard-excluded (reason)
    bifurcation: str = ""          # expected outcome "stuck"/"fell" for bifurcation logs
    extra: dict = field(default_factory=dict)

    # convenience accessors ------------------------------------------------------------------
    @property
    def mass(self): return float(self.header["mass"])
    @property
    def arm_mass(self): return float(self.header["arm_mass"])
    @property
    def length(self): return float(self.header["length"])
    @property
    def tip_inertia(self): return float(self.header.get("tip_inertia", 0.0) or 0.0)
    @property
    def kp(self): return float(self.header["kp"])
    @property
    def kd(self): return float(self.header["kd"])
    @property
    def trajectory(self): return str(self.header.get("trajectory", ""))
    @property
    def is_drop(self): return self.trajectory == DROP_TRAJ
    @property
    def config_key(self):
        """Configuration label used in tables: mounting + tip mass."""
        return f"{self.mount}|m{self.mass:g}"

    def release_index(self):
        """First sample with torque disabled after having been enabled (None if never)."""
        idx = np.flatnonzero(self.te[:-1] & ~self.te[1:])
        return int(idx[0] + 1) if len(idx) else None

    def free_segment(self):
        """(start, stop) of the first free-swing segment, or None."""
        r = self.release_index()
        if r is None:
            return None
        back = np.flatnonzero(self.te[r:])
        return r, (r + int(back[0]) if len(back) else len(self.te))


def outcome(q: np.ndarray, seg, threshold_deg: float) -> str:
    """'fell' if the arm moved more than threshold_deg from the release angle in the free
    segment, else 'stuck'. Works for measured or simulated trajectories."""
    if seg is None:
        return ""
    a, b = seg
    disp = np.degrees(np.max(np.abs(q[a:b] - q[a])))
    return "fell" if disp > threshold_deg else "stuck"


def default_mount_id(session: str, length: float, arm_mass: float) -> str:
    return f"{session}_L{length * 1000:.0f}_a{arm_mass * 1000:.1f}g"


def load_logs(cfg: Config, data_dir: str | None = None, verbose: bool = False) -> list[Log]:
    """Load every *.json / *.json.gz directly in the motor's data directory (sub-folders such as aborted/
    are ignored), resample, and attach session / mounting / exclusion / bifurcation metadata."""
    data_dir = data_dir or cfg["data_dir"]
    files = sorted(glob.glob(os.path.join(data_dir, "*.json"))
                   + glob.glob(os.path.join(data_dir, "*.json.gz")))
    if not files:
        raise FileNotFoundError(f"no *.json or *.json.gz logs in {data_dir}")
    logs = []
    for path in files:
        name = os.path.basename(path).split(".json")[0]
        with (gzip.open if path.endswith(".gz") else open)(path, "rt") as f:
            raw = json.load(f)
        if "arm_mass" not in raw:
            raw["arm_mass"] = raw.pop("arm-mass", 0.0)
        m = STAMP_RE.match(name)
        stamp = f"{m.group(1)}_{m.group(2)}" if m else name
        date = m.group(1) if m else "unknown"
        rs = resample(raw["entries"], cfg["dt"])
        header = {k: raw.get(k) for k in HEADER_KEYS}
        if header.get("tip_inertia") is None:
            header["tip_inertia"] = 0.0
        log = Log(name=name, path=path, stamp=stamp, date=date, header=header, **rs)

        # --- assignment by default rules, then overrides ------------------------------------
        log.session = cfg.session_of_date(date)
        mid = default_mount_id(log.session, log.length, log.arm_mass)
        log.mount = cfg["mount_names"].get(mid, mid)
        ov = _match_prefix(cfg["file_overrides"], name)
        if ov:
            log.session = ov.get("session", log.session)
            log.mount = ov.get("mount", log.mount)
            if ov.get("exclude"):
                log.exclude = str(ov.get("exclude"))
        ex = _match_prefix(cfg["exclude"], name)
        if ex:
            log.exclude = str(ex)
        bif = _match_prefix(cfg["bifurcation"], name)
        if bif:
            log.bifurcation = str(bif)
        logs.append(log)
    if verbose:
        print(f"[data] {cfg.motor}: {len(logs)} logs from {data_dir}")
    return logs


def _match_prefix(table: dict, name: str):
    """Config tables are keyed by a filename prefix (usually the 'YYYY-MM-DD_HHMMSS' stamp)."""
    for key, val in table.items():
        if name.startswith(key):
            return val
    return None


# ----------------------------------------------------------------------------------------------
# Splits
# ----------------------------------------------------------------------------------------------
def parse_holdout(spec: str):
    """Return a predicate log -> True if the log is in the TEST set.

    Specs:
      none                          no test set
      config:M@L[@SESSION],...      hold out whole configurations (tip mass M kg at length L m,
                                    optionally only in one session)
      length:L                      train on the other lengths, test on length L
      kp:K[,K2]                     hold out firmware gain(s) (BAM-style; not recommended)
      session:S                     hold out a whole session
      mount:ID                      hold out a whole mounting
    """
    spec = (spec or "none").strip()
    if spec == "none":
        return lambda log: False
    kind, _, arg = spec.partition(":")
    if kind == "config":
        pairs = []
        for item in arg.split(","):
            parts = item.split("@")
            pairs.append((float(parts[0]), float(parts[1]), parts[2] if len(parts) > 2 else None))

        def pred(log):
            return any(abs(log.mass - m) < 1e-6 and abs(log.length - L) < 1e-6 and
                       (s is None or log.session == s) for m, L, s in pairs)
        return pred
    if kind == "length":
        Ls = [float(x) for x in arg.split(",")]
        return lambda log: any(abs(log.length - L) < 1e-6 for L in Ls)
    if kind == "kp":
        ks = [float(x) for x in arg.split(",")]
        return lambda log: any(abs(log.kp - k) < 1e-9 for k in ks)
    if kind == "session":
        ss = arg.split(",")
        return lambda log: log.session in ss
    if kind == "mount":
        ms = arg.split(",")
        return lambda log: log.mount in ms
    raise ValueError(f"unknown holdout spec '{spec}'")


def split_logs(logs, holdout: str, include_bifurcation: bool = False):
    """Partition logs into (train, test, bifurcation_scored_only, excluded).

    Bifurcation logs are left out of both MAE sets unless include_bifurcation=True (they are
    always scored as a stuck/fell classification by the evaluator)."""
    is_test = parse_holdout(holdout)
    train, test, bif, excl = [], [], [], []
    for log in logs:
        if log.exclude:
            excl.append(log)
        elif log.bifurcation and not include_bifurcation:
            bif.append(log)
        elif is_test(log):
            test.append(log)
        else:
            train.append(log)
    return train, test, bif, excl


# ----------------------------------------------------------------------------------------------
# Batched arrays
# ----------------------------------------------------------------------------------------------
class Batch:
    """Logs stacked into (T, N) arrays (padded with the last value; `valid` masks padding).

    Attributes: goal, te (float 0/1), qm (measured q), valid (T,N); q0, dq0, mass, arm, L, tip,
    kp, kd (N,); logs (list); dt.
    """

    def __init__(self, logs: list[Log], dt: float):
        if not logs:
            raise ValueError("empty batch")
        self.logs = list(logs)
        self.dt = float(dt)
        self.N = len(logs)
        self.T = max(len(l.t) for l in logs)
        T, N = self.T, self.N

        def stack(attr, dtype=float):
            a = np.empty((T, N), dtype=dtype)
            for j, l in enumerate(logs):
                v = getattr(l, attr)
                a[: len(v), j] = v
                a[len(v):, j] = v[-1]
            return a

        self.goal = stack("goal")
        self.te = stack("te").astype(float)
        self.qm = stack("q")
        self.valid = np.zeros((T, N), dtype=bool)
        for j, l in enumerate(logs):
            self.valid[: len(l.t), j] = True
        self.q0 = np.array([l.q[0] for l in logs])
        self.dq0 = np.array([l.dq[0] for l in logs])
        self.mass = np.array([l.mass for l in logs])
        self.arm = np.array([l.arm_mass for l in logs])
        self.L = np.array([l.length for l in logs])
        self.tip = np.array([l.tip_inertia for l in logs])
        self.kp = np.array([l.kp for l in logs])
        self.kd = np.array([l.kd for l in logs])
        # Per-frame weight template: valid frames = 1, free-swing frames reweighted in weights().
        self.free = (self.te < 0.5) & self.valid

    def weights(self, w_free: float = 1.0) -> np.ndarray:
        """(T,N) weights for the per-log weighted MAE: 1 on driven frames, w_free on free-swing
        frames, 0 on padding."""
        w = self.valid.astype(float)
        if w_free != 1.0:
            w[self.free] = w_free
        return w

    def subset(self, idx) -> "Batch":
        return Batch([self.logs[i] for i in idx], self.dt)


def summarize_counts(logs: list[Log], deploy_kp: float = 100.0) -> dict:
    """Counts per session and per mounting (used by tests and `python -m actubench.datainfo`)."""
    from collections import Counter, defaultdict
    sess = Counter(l.session for l in logs)
    mounts = Counter(l.mount for l in logs)
    masses = defaultdict(set)
    for l in logs:
        masses[l.mount].add(l.mass)
    return {
        "n_logs": len(logs),
        "sessions": dict(sorted(sess.items())),
        "mounts": dict(sorted(mounts.items())),
        "mount_masses": {k: sorted(v) for k, v in sorted(masses.items())},
        "excluded": [l.name for l in logs if l.exclude],
        "bifurcation": {l.stamp: l.bifurcation for l in logs if l.bifurcation},
        "drops": sum(l.is_drop for l in logs),
        "deploy_logs": sum(l.kp >= deploy_kp for l in logs),
    }
