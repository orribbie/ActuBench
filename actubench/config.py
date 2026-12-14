"""Per-motor configuration (configs/<motor>.json).

The config is the ONLY place where bench bookkeeping lives: data directory, torque scale K per
session, session/mounting assignment overrides, exclusions, bifurcation (stuck/fell) logs, drive
torque limit, nominal armature, parameter bounds and initial values. Everything has a default
rule so that new logs dropped into the data directory are picked up with no code change:

    session  = the log's date (YYYY-MM-DD from the filename), after `date_alias`
    mounting = "<session>_L<length mm>_a<arm_mass g>g"  (i.e. the tuple (session, length, arm_mass)),
               renamed through `mount_names` if listed there
    per-file `file_overrides[<stamp>]` may set "session", "mount" and/or "exclude" directly.

A session without a "K" (or "r") entry in `sessions` gets a FREE torque scale in every variant.
"""

from __future__ import annotations

import json
import os
import re

PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def workspace(new=False) -> str:
    """The folder that holds configs/, data/, models/ and out/. That's the current folder if it has a
    configs/ folder, otherwise the cloned repository. With new=True, a folder outside the clone
    becomes a workspace of its own."""
    cwd = os.getcwd()
    clone = os.path.isdir(os.path.join(PKG_ROOT, "configs"))
    if os.path.isdir(os.path.join(cwd, "configs")) or not clone:
        return cwd
    inside = os.path.commonpath([os.path.realpath(cwd), os.path.realpath(PKG_ROOT)]) == os.path.realpath(PKG_ROOT)
    return cwd if new and not inside else PKG_ROOT


WORKSPACE = workspace()
CONFIG_DIR = os.path.join(WORKSPACE, "configs")
OUT_DIR = os.path.join(WORKSPACE, "out")

# Defaults used when a key is missing from the config file.
DEFAULTS = {
    "dt": 0.004,
    "deploy_kp": 100.0,
    "stuck_threshold_deg": 10.0,
    "sessions": {},
    "date_alias": {},
    "mount_names": {},
    "file_overrides": {},
    "exclude": {},
    "bifurcation": {},
    "length_scale_mounts": [],
    "default_holdout": "none",
    "bounds": {},
    "init": {},
}

# Generic bounds / initial values, overridden per motor by the config file.
GENERIC_BOUNDS = {
    "foff": [0.2, 3.0],
    "armature": [0.005, 0.3],
    "delay": [0.0, 0.02],
    "Fc": [0.0, 1.5],
    "dFs": [0.0, 1.5],
    "vs": [0.002, 0.5],
    "alpha": [0.5, 10.0],
    "b": [0.0, 1.0],
    "k_g": [0.0, 0.3],
    "k_r": [0.0, 0.05],
    "k_m": [0.0, 0.2],
    "c_ls": [0.0, 3.0],
    "delta": [-0.35, 0.35],
    "r": [0.8, 1.6],
    "s": [0.8, 1.2],
}
GENERIC_INIT = {
    "foff": 1.0,
    "armature": 0.05, "delay": 0.001, "Fc": 0.2, "dFs": 0.1, "vs": 0.05, "alpha": 2.0,
    "b": 0.05, "k_g": 0.01, "k_r": 0.002, "k_m": 0.01, "c_ls": 0.0, "delta": 0.0,
    "r": 1.0, "s": 1.0,
}


class Config(dict):
    """dict with a few helpers; keys are those of configs/<motor>.json plus DEFAULTS."""

    @property
    def motor(self) -> str:
        return self["motor"]

    def session_of_date(self, date: str) -> str:
        return self["date_alias"].get(date, date)

    def session_K(self, session: str):
        """Torque-scale ratio K (reported/true) of a session, or None when unknown."""
        s = self["sessions"].get(session, {})
        return s.get("K")

    def session_r(self, session: str):
        """Fixed true-torque-per-firmware-unit r of a session (1/K, or explicit 'r'), or None."""
        s = self["sessions"].get(session, {})
        if "r" in s:
            return float(s["r"])
        if "K" in s:
            return 1.0 / float(s["K"])
        return None

    def bound(self, kind: str):
        return list(self["bounds"].get(kind, GENERIC_BOUNDS[kind]))

    def init(self, name: str, kind: str):
        """Initial value: exact name (e.g. 'delta[<mount>]') first, then the kind ('delta')."""
        if name in self["init"]:
            return float(self["init"][name])
        if kind in self["init"]:
            return float(self["init"][kind])
        return float(GENERIC_INIT[kind])


def _strip_comments(d):
    if isinstance(d, dict):
        return {k: _strip_comments(v) for k, v in d.items() if not k.startswith("comment")}
    return d


def load_config(motor_or_path: str) -> Config:
    """Load configs/<motor>.json (or an explicit path) and fill defaults."""
    path = motor_or_path
    if not path.endswith(".json"):
        path = os.path.join(CONFIG_DIR, f"{motor_or_path}.json")
    if not os.path.exists(path):
        raise SystemExit(f"no config for '{motor_or_path}' ({path}). Create one with: actubench new {motor_or_path}")
    with open(path) as f:
        raw = json.load(f)
    cfg = Config(DEFAULTS)
    cfg.update(_strip_comments(raw))
    cfg["config_path"] = os.path.abspath(path)
    for key in ("motor", "data_dir", "tau_fw_max"):
        if key not in cfg:
            raise KeyError(f"{path}: missing required key '{key}'")
    if "a0_scale_session" not in cfg:                   # the baseline uses the latest measured scale
        known = sorted(s for s in cfg["sessions"] if cfg.session_r(s) is not None)
        cfg["a0_scale_session"] = known[-1] if known else None
    if not os.path.isabs(cfg["data_dir"]):              # relative to the folder that holds configs/
        cfg["data_dir"] = os.path.join(os.path.dirname(os.path.dirname(cfg["config_path"])), cfg["data_dir"])
    return cfg


def dump_config(raw: dict, path: str):
    text = re.sub(r"\[\s+([-+.\de]+),\s+([-+.\de]+)\s+\]", r"[\1, \2]", json.dumps(raw, indent=2))
    with open(path, "w") as f:
        f.write(text + "\n")


def update_config_file(path: str, edit):
    """Apply edit(raw dict) to a config file, keeping its comments."""
    with open(path) as f:
        raw = json.load(f)
    edit(raw)
    dump_config(raw, path)
