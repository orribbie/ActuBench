"""Run logging: per-tick arrays -> NPZ, slow polls, events, meta.yaml."""
import json
import os
import subprocess
import time
from datetime import datetime, timezone

import numpy as np
import yaml

TICK_FIELDS = ["t_cmd", "t_rx", "cmd", "cmd2", "pos", "vel", "tau", "temp",
               "fault", "miss"]


class RunLog:
    def __init__(self, out_dir, meta: dict):
        self.dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.meta = dict(meta)
        self.meta["t_start_utc"] = datetime.now(timezone.utc).isoformat()
        try:
            self.meta["git_rev"] = subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=os.path.dirname(__file__), text=True).strip()
        except Exception:
            self.meta["git_rev"] = "unknown"
        self.rows = {k: [] for k in TICK_FIELDS}
        self.slow = []          # dicts with t + snapshot fields
        self.events = []        # (t_monotonic, text)
        self.t0 = time.monotonic()

    def tick(self, t_cmd, t_rx, cmd, fb, cmd2=0.0, miss=0):
        r = self.rows
        r["t_cmd"].append(t_cmd - self.t0)
        r["t_rx"].append((t_rx - self.t0) if t_rx is not None else np.nan)
        r["cmd"].append(cmd)
        r["cmd2"].append(cmd2)
        if fb is not None:
            r["pos"].append(fb.pos); r["vel"].append(fb.vel)
            r["tau"].append(fb.tau); r["temp"].append(fb.temp)
            r["fault"].append(fb.fault_bits)
        else:
            for k in ("pos", "vel", "tau", "temp", "fault"):
                r[k].append(np.nan)
        r["miss"].append(miss)

    def slow_poll(self, snapshot: dict):
        snapshot = dict(snapshot)
        snapshot["t"] = time.monotonic() - self.t0
        self.slow.append(snapshot)

    def event(self, text: str):
        t = time.monotonic() - self.t0
        self.events.append((t, text))
        print(f"[{t:9.3f}] {text}", flush=True)

    def save(self, extra_meta: dict = None):
        if extra_meta:
            self.meta.update(extra_meta)
        self.meta["t_end_utc"] = datetime.now(timezone.utc).isoformat()
        n_miss = int(np.nansum(self.rows["miss"])) if self.rows["miss"] else 0
        n = len(self.rows["t_cmd"])
        self.meta["n_ticks"] = n
        self.meta["n_deadline_miss"] = n_miss
        self.meta["deadline_miss_frac"] = (n_miss / n) if n else 0.0

        arrays = {k: np.asarray(v, dtype=float) for k, v in self.rows.items()}
        if self.slow:
            keys = sorted({k for s in self.slow for k in s})
            for k in keys:
                arrays[f"slow_{k}"] = np.asarray(
                    [s.get(k, np.nan) for s in self.slow], dtype=float)
        np.savez_compressed(os.path.join(self.dir, "run.npz"), **arrays)

        with open(os.path.join(self.dir, "events.log"), "w") as f:
            for t, txt in self.events:
                f.write(f"{t:.6f}\t{txt}\n")
        with open(os.path.join(self.dir, "meta.yaml"), "w") as f:
            yaml.safe_dump(self.meta, f, sort_keys=False)
        print(f"saved {self.dir}  (ticks={n}, misses={n_miss})")

    def save_json(self, name: str, obj):
        with open(os.path.join(self.dir, name), "w") as f:
            json.dump(obj, f, indent=2, default=str)


def make_run_dir(base, test, model, unit):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    d = os.path.join(base, f"{stamp}_{test}_{model}_{unit}")
    os.makedirs(d, exist_ok=True)
    return d
