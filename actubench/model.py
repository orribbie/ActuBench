"""Model variants and the parameter space.

A *variant* is a set of flags (see VARIANTS). A ParamSpace turns the flags + the config + the set
of logs being fitted into a list of named parameters, each either FREE (optimized in a bounded
box) or FIXED (at a value). Parameter names:

    global      armature, delay, Fc, dFs, vs, alpha, b, k_g, k_r, k_m, c_ls
    per mount   delta[<mount>]      zero offset (or 'delta' when the variant uses one global zero)
    per session r[<session>]        true torque per firmware torque unit (or 'r' when global)
    per mount   s[<mount>]          tip-radius scale (only mounts listed for the length variant)

Physics (see docs/model.md) consumes these through ParamSpace.physical(), which expands a population
of named values into the per-(member, log) arrays the simulator needs.
"""

from __future__ import annotations

import copy
import json
import os
from dataclasses import dataclass

import numpy as np

from .config import Config

# ----------------------------------------------------------------------------------------------
# Variants
# ----------------------------------------------------------------------------------------------
# zero:   'global' (one offset for every log) | 'mount' (one per mounting)
# scale:  'global_fixed'  one r for all logs, fixed at 1/K of cfg['a0_scale_session']
#         'session_fixed' r per session fixed at 1/K (sessions without K get a free r)
#         'session_free'  r per session free within bounds['r']
# length: False | True (mounts in cfg['length_scale_mounts'] get a free s; their session's r is
#         tied to cfg['a0_scale_session'], i.e. they do NOT get their own torque scale)
# stribeck: static friction Fs = Fc + dFs with Stribeck transition exp(-(|v|/vs)^alpha)
# load:   load-dependent friction k_g|G sin| + k_r (m+arm) g + k_m |tau_motor|
# load_static: extra static-only load gain c_ls (amplitude of the Stribeck bump grows with load)
# alpha_free: fit the Stribeck exponent (default fixed at 2 = Gaussian)
# substeps: integration sub-steps per 4 ms sample
# zoh: hold each command until the next sample arrives (what the drive does) instead of blending
# off_scale: free multiplier `foff` on the friction budget while torque is off (free swing)
BASE_FLAGS = dict(zero="global", scale="global_fixed", length=False, stribeck=False,
                  load=False, load_static=False, alpha_free=False, delay_free=True, substeps=1,
                  off_scale=False, zoh=False)

VARIANTS = {
    "A0": dict(),
    "A1": dict(zero="mount", scale="session_fixed", substeps=2),
    "A2": dict(zero="mount", scale="session_fixed", stribeck=True, substeps=2),
    "A3": dict(zero="mount", scale="session_fixed", stribeck=True, load=True, substeps=2),
    "A4": dict(zero="mount", scale="session_free", stribeck=True, load=True, substeps=2),
    "A4L": dict(zero="mount", scale="session_free", length=True, stribeck=True, load=True,
                substeps=2),
    "A5": dict(zero="mount", scale="session_fixed", stribeck=True, load=True, substeps=2, zoh=True),
    "A6": dict(zero="mount", scale="session_free", length=True, stribeck=True, load=True,
               substeps=2, zoh=True, off_scale=True),
    "A7": dict(zero="mount", scale="session_fixed", load=True, substeps=2),
}
VARIANT_DOC = {
    "A0": "BAM kdf_m1 equivalent: kd-scaled law, Coulomb+viscous, one global zero, fixed global scale",
    "A1": "A0 + per-mounting zero + per-session torque scale (fixed at 1/K)",
    "A2": "A1 + static friction (breakaway) + Stribeck transition",
    "A3": "A2 + load-dependent friction (|gravity torque|, radial load, |motor torque|)",
    "A4": "A3 with the torque scale free per session",
    "A4L": "A4, but length-scale mounts get a free tip-radius scale and share the reference session's torque scale",
    "A5": "A3 + command hold (the drive holds each 4 ms command until the next). Released RS03 model",
    "A6": "A4L + command hold + a separate friction scale while torque is off. Released RS06 model",
    "A7": "A3 without the breakaway term. Released EL05 model",
}

GLOBAL_KINDS = ("armature", "delay", "Fc", "dFs", "vs", "alpha", "b", "k_g", "k_r", "k_m", "c_ls", "foff")


def variant_flags(variant: str, overrides: dict | None = None) -> dict:
    if variant not in VARIANTS:
        raise KeyError(f"unknown variant {variant}; available: {list(VARIANTS)}")
    flags = dict(BASE_FLAGS)
    flags.update(VARIANTS[variant])
    for k, v in (overrides or {}).items():
        if k not in flags:
            raise KeyError(f"unknown flag {k}")
        flags[k] = type(flags[k])(v) if not isinstance(flags[k], bool) else _to_bool(v)
    return flags


def _to_bool(v):
    if isinstance(v, str):
        return v.lower() in ("1", "true", "yes", "on")
    return bool(v)


# ----------------------------------------------------------------------------------------------
# Parameter space
# ----------------------------------------------------------------------------------------------
@dataclass
class PDef:
    name: str
    kind: str
    lo: float
    hi: float
    value: float          # initial value (free) or fixed value
    free: bool


class ParamSpace:
    """Named parameters of one variant for one set of logs (mounts/sessions present in them)."""

    def __init__(self, cfg: Config, variant: str, logs, flag_overrides: dict | None = None,
                 fixes: dict | None = None, init: dict | None = None):
        self.cfg = cfg
        self.variant = variant
        self.flags = variant_flags(variant, flag_overrides)
        self.mounts = sorted({l.mount for l in logs})
        self.sessions = sorted({l.session for l in logs})
        self.tau_max = float(cfg["tau_fw_max"])
        fixes = dict(fixes or {})
        init = dict(init or {})
        f = self.flags
        defs: list[PDef] = []

        def add(name, kind, free, value=None):
            lo, hi = cfg.bound(kind)
            if value is None:
                value = init.get(name, cfg.init(name, kind))
            value = float(np.clip(value, lo, hi)) if free else float(value)
            defs.append(PDef(name, kind, lo, hi, value, free))

        # --- global physics ----------------------------------------------------------------
        add("armature", "armature", True)
        add("delay", "delay", f["delay_free"], None if f["delay_free"] else 0.0)
        add("Fc", "Fc", True)
        add("b", "b", True)
        if f["stribeck"]:
            add("dFs", "dFs", True)
            add("vs", "vs", True)
            add("alpha", "alpha", f["alpha_free"], None if f["alpha_free"] else 2.0)
        else:
            add("dFs", "dFs", False, 0.0)
            add("vs", "vs", False, 1.0)
            add("alpha", "alpha", False, 2.0)
        for k in ("k_g", "k_r", "k_m"):
            add(k, k, f["load"], None if f["load"] else 0.0)
        add("c_ls", "c_ls", f["load"] and f["load_static"],
            None if (f["load"] and f["load_static"]) else 0.0)
        # friction budget multiplier while torque is OFF (free swing)
        add("foff", "foff", f["off_scale"], None if f["off_scale"] else 1.0)

        # --- zero offsets ------------------------------------------------------------------
        if f["zero"] == "global":
            add("delta", "delta", True)
        else:
            for m in self.mounts:
                add(f"delta[{m}]", "delta", True)

        # --- torque scale ------------------------------------------------------------------
        self.r_tie = {}                       # session -> session whose r it uses
        ref = cfg.get("a0_scale_session")
        length_mounts = [m for m in cfg["length_scale_mounts"] if m in self.mounts] \
            if f["length"] else []
        self.length_mounts = length_mounts
        if f["scale"] == "global_fixed":
            r_ref = cfg.session_r(ref) if ref else None
            add("r", "r", r_ref is None, r_ref)
        else:
            if length_mounts:
                if ref is None:
                    raise ValueError("length variant needs cfg['a0_scale_session']")
                tied = {l.session for l in logs if l.mount in length_mounts}
                for s in tied:
                    if s != ref:
                        self.r_tie[s] = ref
            r_sessions = sorted({self.r_tie.get(s, s) for s in self.sessions} |
                                ({ref} if self.r_tie else set()))
            for s in r_sessions:
                r_cfg = cfg.session_r(s)
                if f["scale"] == "session_fixed":
                    add(f"r[{s}]", "r", r_cfg is None, r_cfg)
                else:
                    add(f"r[{s}]", "r", True,
                        init.get(f"r[{s}]", r_cfg if r_cfg is not None else cfg.init("r", "r")))

        # --- tip-radius scale --------------------------------------------------------------
        for m in length_mounts:
            add(f"s[{m}]", "s", True)

        # --- user fixes (name=value), applied last --------------------------------------------
        byname = {d.name: d for d in defs}
        for name, val in fixes.items():
            if name not in byname:
                raise KeyError(f"--fix {name}: no such parameter in {variant} "
                               f"(have {list(byname)})")
            byname[name].free = False
            byname[name].value = float(val)
        self.defs = defs
        self.byname = byname
        self.free_defs = [d for d in defs if d.free]
        self.D = len(self.free_defs)
        self.lo = np.array([d.lo for d in self.free_defs])
        self.hi = np.array([d.hi for d in self.free_defs])

    # --- naming for a log --------------------------------------------------------------------
    def delta_name(self, log):
        return "delta" if self.flags["zero"] == "global" else f"delta[{log.mount}]"

    def r_name(self, log):
        if self.flags["scale"] == "global_fixed":
            return "r"
        return f"r[{self.r_tie.get(log.session, log.session)}]"

    def s_name(self, log):
        return f"s[{log.mount}]" if log.mount in self.length_mounts else None

    def bind(self, logs) -> dict:
        """Per-log parameter names for a batch of logs (used by physical())."""
        return {"delta": [self.delta_name(l) for l in logs],
                "r": [self.r_name(l) for l in logs],
                "s": [self.s_name(l) for l in logs],
                "W": np.array([(l.mass + l.arm_mass) * 9.80665 for l in logs])}

    # --- vector <-> values ---------------------------------------------------------------------
    def x0_unit(self) -> np.ndarray:
        v = np.array([d.value for d in self.free_defs])
        return (v - self.lo) / np.maximum(self.hi - self.lo, 1e-300)

    def values_from_unit(self, X: np.ndarray) -> dict:
        """X: (P, D) in [0,1] -> {name: (P,) array} for EVERY parameter (fixed ones broadcast)."""
        X = np.atleast_2d(X)
        P = X.shape[0]
        V = {d.name: np.full(P, d.value) for d in self.defs}
        phys = self.lo + np.clip(X, 0.0, 1.0) * (self.hi - self.lo)
        for j, d in enumerate(self.free_defs):
            V[d.name] = phys[:, j]
        return V

    def unit_from_values(self, values: dict) -> np.ndarray:
        v = np.array([values.get(d.name, d.value) for d in self.free_defs], dtype=float)
        return np.clip((v - self.lo) / np.maximum(self.hi - self.lo, 1e-300), 0.0, 1.0)

    def values_dict(self, x_unit: np.ndarray) -> dict:
        """Single member -> {name: float}."""
        V = self.values_from_unit(np.atleast_2d(x_unit))
        return {k: float(v[0]) for k, v in V.items()}

    def population_from_values(self, values: dict, P: int = 1) -> dict:
        """{name: float} -> {name: (P,) array}; missing names take the space's value."""
        return {d.name: np.full(P, float(values.get(d.name, d.value))) for d in self.defs}

    # --- expansion for the simulator ---------------------------------------------------------
    @staticmethod
    def physical(V: dict, binding: dict) -> dict:
        """{name: (P,)} + binding -> arrays for sim.rollout: globals (P,1), per-log (P,N)."""
        def col(name):
            return np.asarray(V[name], dtype=float)[:, None]
        P = len(next(iter(V.values())))
        N = len(binding["delta"])

        def per_log(names, default=1.0):
            out = np.empty((P, N))
            cache = {}
            for j, nm in enumerate(names):
                if nm is None:
                    out[:, j] = default
                else:
                    if nm not in cache:
                        cache[nm] = np.asarray(V.get(nm, np.full(P, default)), dtype=float)
                    out[:, j] = cache[nm]
            return out
        pp = {k: col(k) for k in GLOBAL_KINDS}
        pp["delta"] = per_log(binding["delta"], 0.0)
        pp["r"] = per_log(binding["r"], 1.0)
        pp["s"] = per_log(binding["s"], 1.0)
        pp["W"] = binding["W"][None, :]
        return pp

    # --- reporting -------------------------------------------------------------------------------
    def table(self, values: dict) -> list:
        rows = []
        for d in self.defs:
            v = float(values.get(d.name, d.value))
            flag = ""
            if d.free and d.hi > d.lo:
                span = d.hi - d.lo
                if v - d.lo < 0.01 * span:
                    flag = "AT_LOWER"
                elif d.hi - v < 0.01 * span:
                    flag = "AT_UPPER"
            rows.append(dict(name=d.name, value=v, free=d.free, lo=d.lo, hi=d.hi, flag=flag))
        return rows


# ----------------------------------------------------------------------------------------------
# Params files
# ----------------------------------------------------------------------------------------------
PARAMS_FORMAT = "actubench-params-v1"


def derived(values: dict) -> dict:
    """Human-readable derived quantities (Fs = Fc + dFs, K = 1/r)."""
    out = {"Fs": values.get("Fc", 0.0) + values.get("dFs", 0.0)}
    for k, v in values.items():
        if k == "r" or k.startswith("r["):
            out["K" + k[1:]] = 1.0 / v if v else float("nan")
    return out


def delay_text(doc: dict) -> str:
    """The command delay as far as the fit can know it. With held commands the simulator applies delay in
    whole sub-steps, so every value inside a step gives the same motion."""
    v, f = doc["values"]["delay"], doc["flags"]
    if not f.get("zoh"):
        return f"{v * 1000:.1f} ms"
    h = doc.get("dt", 0.004) / f["substeps"] * 1000
    k = int(np.ceil(v * 1000 / h - 1e-9))
    return "0 ms" if k == 0 else f"under {h:g} ms" if k == 1 else f"{(k - 1) * h:g} to {k * h:g} ms"


def save_params(path: str, space: ParamSpace, values: dict, extra: dict | None = None):
    doc = {
        "format": PARAMS_FORMAT,
        "motor": space.cfg.motor,
        "variant": space.variant,
        "variant_doc": VARIANT_DOC.get(space.variant, ""),
        "flags": space.flags,
        "tau_fw_max": space.tau_max,
        "dt": space.cfg["dt"],
        "values": {d.name: float(values.get(d.name, d.value)) for d in space.defs},
        "derived": derived(values),
        "free": [d.name for d in space.free_defs],
        "bounds": {d.name: [d.lo, d.hi] for d in space.defs},
        "r_tie": space.r_tie,
        "length_mounts": space.length_mounts,
        "mounts": space.mounts,
        "sessions": space.sessions,
        "config": os.path.basename(space.cfg.get("config_path") or ""),
    }
    if extra:
        doc.update(extra)
    with open(path, "w") as f:
        json.dump(doc, f, indent=1, default=_json_default)


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def load_params(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def is_bam_params(doc: dict) -> bool:
    return "model" in doc and "actuator" in doc and doc.get("format") != PARAMS_FORMAT


def space_for_params(cfg: Config, doc: dict, logs, substeps: int | None = None) -> ParamSpace:
    """Rebuild the ParamSpace of a saved params file for (possibly different) logs. Mounts or
    sessions not present in the file keep their config/init defaults (reported by the caller)."""
    flags = copy.deepcopy(doc["flags"])
    if substeps is not None:
        flags["substeps"] = int(substeps)
    space = ParamSpace(cfg, doc["variant"], logs, flag_overrides=flags)
    return space
