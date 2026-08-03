#!/usr/bin/env python3
"""Turn a run directory into metrics + plots + ledger entry.

Usage:
    python3 analyze.py runs/20260716_..._t3_rs06_SN001 [--no-ledger]
    python3 analyze.py runs/..._t9_... --mass 2.0 --radius 0.2   # T9 decay

Reads run.npz + meta.yaml + events.log, dispatches on the test id, writes
  <run>/metrics.json, <run>/plot_*.png
and appends the metrics to results/<model>_<unit>.yaml (the per-unit ledger).
"""
import argparse
import json
import os
import sys
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from scipy import optimize, signal

HERE = os.path.dirname(os.path.abspath(__file__))
LEDGER_DIR = os.path.join(HERE, "results")


# ---------------------------------------------------------------- loading

def load_run(run_dir):
    data = dict(np.load(os.path.join(run_dir, "run.npz")))
    with open(os.path.join(run_dir, "meta.yaml")) as f:
        meta = yaml.safe_load(f)
    events = []
    ev_path = os.path.join(run_dir, "events.log")
    if os.path.exists(ev_path):
        with open(ev_path) as f:
            for line in f:
                t, _, txt = line.partition("\t")
                events.append((float(t), txt.strip()))
    return data, meta, events


def segments(events, label_prefix):
    """[(t_start, t_end, label)] for every loop whose label starts with prefix."""
    out, start, lab = [], None, None
    for t, txt in events:
        if txt.startswith("loop start [") and f"[{label_prefix}" in txt:
            start = t
            lab = txt.split("[", 1)[1].split("]", 1)[0]
        elif txt.startswith("loop done") and start is not None and f"[{lab}]" in txt:
            out.append((start, t, lab))
            start = None
    return out


def seg_mask(data, t0, t1):
    t = data["t_cmd"]
    return (t >= t0) & (t <= t1)


def valid(data, m):
    return m & np.isfinite(data["pos"])


# ---------------------------------------------------------------- helpers

def step_metrics(t, y, y0, y1):
    """Rise 10-90%, settle +/-2%, overshoot %, steady-state error."""
    d = y1 - y0
    if abs(d) < 1e-9:
        return None
    yn = (y - y0) / d
    try:
        i10 = np.argmax(yn >= 0.1)
        i90 = np.argmax(yn >= 0.9)
        rise = t[i90] - t[i10] if i90 > i10 else np.nan
    except ValueError:
        rise = np.nan
    band = 0.02
    outside = np.abs(yn - 1.0) > band
    settle = t[np.max(np.nonzero(outside))] - t[0] if outside.any() else 0.0
    overshoot = float(max(0.0, (np.max(yn) - 1.0) * 100)) if d != 0 else np.nan
    n_tail = max(1, len(y) // 5)
    sse = float(np.mean(y[-n_tail:]) - y1)
    return {"rise_s": float(rise), "settle_s": float(settle),
            "overshoot_pct": overshoot, "sse_rad": sse}


def frf(t, u, y, fs):
    """H1 FRF + coherence between command u and response y on a uniform grid."""
    tt = np.arange(t[0], t[-1], 1.0 / fs)
    uu = np.interp(tt, t, u)
    yy = np.interp(tt, t, y)
    uu -= np.mean(uu)
    yy -= np.mean(yy)
    nseg = min(len(uu), 4096)
    f, Puu = signal.welch(uu, fs, nperseg=nseg)
    # scipy csd(x, y) conjugates the FIRST argument: csd(u, y) = E[U* Y],
    # so H1 = csd(u, y) / welch(u) has the correct (lagging) phase sign.
    _, Puy = signal.csd(uu, yy, fs, nperseg=nseg)
    _, Coh = signal.coherence(yy, uu, fs, nperseg=nseg)
    H = Puy / np.maximum(Puu, 1e-20)
    return f, H, Coh


def fit_delay(f, H, coh, fmin=5.0, coh_min=0.9):
    m = (f >= fmin) & (coh >= coh_min) & (f <= 0.9 * f.max())
    if m.sum() < 4:
        return np.nan
    ph = np.unwrap(np.angle(H[m]))
    A = np.vstack([2 * np.pi * f[m], np.ones(m.sum())]).T
    slope, _ = np.linalg.lstsq(A, ph, rcond=None)[0]
    return float(max(0.0, -slope))


def velocity_scale_check(data, min_travel=0.05, max_travel=3.0):
    """Is the reported VELOCITY consistent with the reported POSITION?

    Position is the one absolutely-trusted channel (mechPos is float32 radians
    and the u16 position field was validated against it in T0), so
        integral(v dt)  ==  delta(position)
    must hold. A ratio != 1 means the velocity feedback scale is off, which
    directly biases every impulse-momentum inertia: J_measured = J_true / ratio.

    This is the last free discriminator for the actuator_characteristics.md 13.4
    ambiguity: ratio ~= 1 exonerates the velocity path (so the impulse J stands
    and the gain scale is the culprit); ratio ~= 0.56 on RS03 would instead mean
    the impulse J was inflated and J_true = J_servo.
    """
    t, pos, vel = data["t_cmd"], data["pos"], data["vel"]
    m = np.isfinite(t) & np.isfinite(pos) & np.isfinite(vel)
    t, pos, vel = t[m], pos[m], vel[m]
    if len(t) < 200:
        return None
    # split into windows between big position jumps (u16 wrap) and integrate
    win = max(50, int(len(t) / 40))
    ratios, n_used = [], 0
    for i in range(0, len(t) - win, win):
        s = slice(i, i + win)
        tt, pp, vv = t[s], pos[s], vel[s]
        dpos = pp[-1] - pp[0]
        if abs(dpos) < min_travel or abs(dpos) > max_travel:
            continue                      # too little travel, or a wrap
        if np.max(np.abs(np.diff(pp))) > 0.5:
            continue                      # discontinuity => wrap
        iv = float(np.trapezoid(vv, tt)) if hasattr(np, "trapezoid") \
            else float(np.trapz(vv, tt))
        ratios.append(iv / dpos)
        n_used += 1
    if not ratios:
        return None
    r = np.array(ratios)
    med = float(np.median(r))
    return {"int_v_over_delta_pos": med,
            "iqr": [float(np.percentile(r, 25)), float(np.percentile(r, 75))],
            "n_windows": n_used,
            "velocity_scale_ok": bool(abs(med - 1.0) < 0.10),
            "implied_J_correction": float(1.0 / med) if med else None,
            "note": "integral(v dt)/delta(pos) must be 1.0. If not, J_impulse is "
                    "biased by exactly this factor (J_true = J_measured * ratio)."}


# ---------------------------------------------------------------- per test

def a_t0(run_dir, data, meta, events):
    out = {}
    for name in ("rtt.json", "scaling.json"):
        p = os.path.join(run_dir, name)
        if os.path.exists(p):
            out.update(json.load(open(p)))
    # noise floor from the T0b segment
    for t0, t1, _ in segments(events, "T0b")[:1]:
        m = valid(data, seg_mask(data, t0 + 2, t1))
        pos, vel, tau = data["pos"][m], data["vel"][m], data["tau"][m]
        dp = np.diff(np.unique(pos))
        out["noise"] = {
            "pos_std_rad": float(np.std(pos)),
            "vel_std_rad_s": float(np.std(vel)),
            "tau_std_nm": float(np.std(tau)),
            "pos_quant_rad": float(np.min(dp[dp > 0])) if (dp > 0).any() else 0.0,
        }
    # command->motion latency from T0d square wave
    lats = []
    for t0, t1, _ in segments(events, "T0d")[:1]:
        m = valid(data, seg_mask(data, t0, t1))
        t, cmd, vel = data["t_cmd"][m], data["cmd"][m], data["vel"][m]
        sigma = max(np.std(vel[np.abs(np.gradient(cmd)) < 1e-9][:200]), 1e-6)
        edges = np.nonzero(np.abs(np.diff(cmd)) > 1e-6)[0]
        for e in edges:
            w = slice(e, min(e + 100, len(t)))
            dep = np.nonzero(np.abs(vel[w] - vel[e]) > 5 * sigma)[0]
            if len(dep):
                lats.append(t[e + dep[0]] - t[e])
    if lats:
        out["latency"] = {"cmd_to_motion_ms_median": float(np.median(lats) * 1e3),
                          "cmd_to_motion_ms_p95": float(np.percentile(lats, 95) * 1e3),
                          "n_edges": len(lats)}
    return out


def a_t1(run_dir, data, meta, events):
    out = {}
    # internal consistency: tau_fb vs commanded iq
    m = valid(data, np.ones_like(data["t_cmd"], dtype=bool)) & (np.abs(data["cmd"]) > 1e-3)
    iq, tau = data["cmd"][m], data["tau"][m]
    if m.sum() > 10:
        A = np.vstack([iq, np.ones(len(iq))]).T
        k, b = np.linalg.lstsq(A, tau, rcond=None)[0]
        out["tau_fb_per_iq_cmd"] = {"slope_nm_per_a": float(k), "offset_nm": float(b)}
    # external reference, if the operator filled external_load.csv
    csv = os.path.join(run_dir, "external_load.csv")
    if os.path.exists(csv):
        rows = np.genfromtxt(csv, delimiter=",", names=True)
        iq_e = np.atleast_1d(rows["iq_a"])
        tau_e = np.atleast_1d(rows["tau_meas_nm"])
        A = np.vstack([iq_e, np.ones(len(iq_e))]).T
        k, b = np.linalg.lstsq(A, tau_e, rcond=None)[0]
        pred = A @ np.array([k, b])
        r2 = 1 - np.sum((tau_e - pred) ** 2) / max(np.sum((tau_e - np.mean(tau_e)) ** 2), 1e-12)
        # iq is peak-amps; Kt is quoted per Arms in the manuals
        out["kt"] = {"kt_out_nm_per_apk": float(k),
                     "kt_out_nm_per_arms": float(k * np.sqrt(2)),
                     "offset_nm": float(b), "r2": float(r2), "n": int(len(iq_e))}
        fig, ax = plt.subplots()
        ax.plot(iq_e, tau_e, "o", label="measured")
        ax.plot(iq_e, pred, "-", label=f"fit k={k:.3f} Nm/Apk")
        ax.set_xlabel("iq [A]"); ax.set_ylabel("torque [Nm]"); ax.legend()
        fig.savefig(os.path.join(run_dir, "plot_t1_kt.png"), dpi=120)
    else:
        out["note"] = "external_load.csv missing -- only internal tau_fb slope reported"
    return out


def a_t2(run_dir, data, meta, events):
    p = os.path.join(run_dir, "breakaway.json")
    if not os.path.exists(p):
        return {"note": "no breakaway.json (test tripped early?)"}
    rows = json.load(open(p))
    taus = np.array([r["tau_break_nm_ktnom"] for r in rows])
    by_dir = {d: [abs(r["tau_break_nm_ktnom"]) for r in rows if r["dir"] == d]
              for d in (1, -1)}
    out = {"tau_break_nm_median": float(np.median(np.abs(taus))),
           "tau_break_nm_iqr": [float(np.percentile(np.abs(taus), 25)),
                                float(np.percentile(np.abs(taus), 75))],
           "tau_break_pos_dir": float(np.median(by_dir[1])) if by_dir[1] else None,
           "tau_break_neg_dir": float(np.median(by_dir[-1])) if by_dir[-1] else None,
           "n": len(rows)}
    fig, ax = plt.subplots()
    for d, mk in ((1, "o"), (-1, "s")):
        pts = [(r["pose"], abs(r["tau_break_nm_ktnom"])) for r in rows if r["dir"] == d]
        if pts:
            ax.plot(*zip(*pts), mk, label=f"dir {d:+d}")
    ax.set_xlabel("pose [rad]"); ax.set_ylabel("|tau_break| [Nm]"); ax.legend()
    fig.savefig(os.path.join(run_dir, "plot_t2_breakaway.png"), dpi=120)
    return out


def _stribeck(p, v):
    tc, ts, vs, b = p
    return (tc + (ts - tc) * np.exp(-(np.abs(v) / vs) ** 2)) * np.sign(v) + b * v


def a_t3(run_dir, data, meta, events):
    cfg = meta["config"]
    discard = float(cfg.get("discard_s", 2.0))
    t, cmd = data["t_cmd"], data["cmd"]
    vel, tau = data["vel"], data["tau"]
    # dwell boundaries = command changes
    ch = np.nonzero(np.abs(np.diff(cmd)) > 1e-9)[0]
    bounds = np.concatenate([[0], ch + 1, [len(cmd)]])
    pts = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a < 5 or abs(cmd[a]) < 1e-6:
            continue
        tseg = t[a:b]
        m = (tseg - tseg[0]) > discard
        m &= np.isfinite(vel[a:b]) & np.isfinite(tau[a:b])
        if m.sum() < 5:
            continue
        v_mean = float(np.mean(vel[a:b][m]))
        tau_mean = float(np.mean(tau[a:b][m]))
        if abs(v_mean) > 0.5 * abs(cmd[a]):  # actually reached the dwell speed
            pts.append((v_mean, tau_mean))
    if len(pts) < 6:
        return {"note": f"only {len(pts)} steady dwells found"}
    v = np.array([p[0] for p in pts]); f_ = np.array([p[1] for p in pts])
    A = np.vstack([np.sign(v), v]).T
    (tc, b_), res, _, _ = np.linalg.lstsq(A, f_, rcond=None)
    pred = A @ np.array([tc, b_])
    r2 = 1 - np.sum((f_ - pred) ** 2) / max(np.sum((f_ - np.mean(f_)) ** 2), 1e-12)
    out = {"coulomb_nm": float(tc), "viscous_nm_s_rad": float(b_),
           "r2_coulomb_viscous": float(r2), "n_dwells": len(pts)}
    # optional Stribeck refinement
    try:
        p0 = [tc, 1.3 * tc, 0.05 * np.max(np.abs(v)), b_]
        r = optimize.least_squares(lambda p: _stribeck(p, v) - f_, p0,
                                   bounds=([0, 0, 1e-4, 0], [np.inf] * 4))
        pred_s = _stribeck(r.x, v)
        r2s = 1 - np.sum((f_ - pred_s) ** 2) / max(np.sum((f_ - np.mean(f_)) ** 2), 1e-12)
        if r2s > r2 + 0.01:
            out["stribeck"] = {"tau_c": float(r.x[0]), "tau_s": float(r.x[1]),
                               "v_s": float(r.x[2]), "b": float(r.x[3]),
                               "r2": float(r2s)}
    except Exception:
        pass
    order = np.argsort(v)
    fig, ax = plt.subplots()
    ax.plot(v[order], f_[order], "o", label="steady dwells")
    ax.plot(v[order], pred[order], "-", label=f"Coulomb+viscous r2={r2:.3f}")
    ax.set_xlabel("velocity [rad/s]"); ax.set_ylabel("friction torque [Nm]")
    ax.legend(); ax.grid(True)
    fig.savefig(os.path.join(run_dir, "plot_t3_friction.png"), dpi=120)
    return out


def a_t4(run_dir, data, meta, events):
    m = np.isfinite(data["vel"]) & (np.abs(data["vel"]) > 0.02)
    if m.sum() < 20:
        return {"note": "no motion recorded"}
    v, tau = data["vel"][m], data["tau"][m]
    fig, ax = plt.subplots()
    ax.plot(v, tau, ".", ms=2)
    ax.set_xlabel("backdrive velocity [rad/s]"); ax.set_ylabel("tau_fb [Nm]")
    fig.savefig(os.path.join(run_dir, "plot_t4_backdrive.png"), dpi=120)
    vb = data.get("slow_VBUS")
    return {"drag_tau_abs_median_nm": float(np.median(np.abs(tau))),
            "vel_abs_max_rad_s": float(np.max(np.abs(v))),
            "vbus_max": float(np.nanmax(vb)) if vb is not None and len(vb) else None}


def a_t5(run_dir, data, meta, events):
    t, cmd, pos = data["t_cmd"], data["cmd"], data["pos"]
    kp_arr = data["cmd2"]
    dwell = float(meta["config"]["dwell_s"])
    fs = float(meta["config"]["rate_hz"])
    n_dwell = int(dwell * fs) - 2

    # Only look inside the excitation segments. The settle/repositioning phase
    # runs at repos_kp and its transitions were being scored as "steps",
    # producing junk bins (amp0.0_kp80 -> overshoot 235000%, RS03 2026-07-21).
    segs = segments(events, "T5 g")
    if segs:
        keep = np.zeros(len(cmd), dtype=bool)
        for s0, s1, _ in segs:
            keep |= seg_mask(data, s0, s1)
    else:
        keep = np.ones(len(cmd), dtype=bool)

    # Reject amplitudes that are not one of the configured step sizes (within
    # 20%) -- catches partial edges at segment boundaries.
    want = [float(a) for a in meta["config"]["amplitudes_rad"]]

    def amp_ok(a):
        return any(abs(a - w) <= 0.2 * w for w in want)

    edges = np.nonzero(np.abs(np.diff(cmd)) > 1e-6)[0]
    edges = [e for e in edges if keep[e] and keep[min(e + 1, len(keep) - 1)]]
    rows = []
    for e in edges:
        a, b = e + 1, min(e + 1 + n_dwell, len(t))
        if b - a < 20 or not np.isfinite(pos[a:b]).all():
            continue
        amp = float(abs(cmd[e + 1] - cmd[e]))
        if not amp_ok(amp):
            continue
        mtr = step_metrics(t[a:b], pos[a:b], cmd[e], cmd[e + 1])
        if mtr and abs(mtr.get("overshoot_pct", 0.0)) < 200.0:
            mtr["amp_rad"] = amp
            mtr["kp"] = float(kp_arr[e + 1])
            rows.append(mtr)
    if not rows:
        return {"note": "no steps detected"}
    out = {"n_steps": len(rows), "by_amp_kp": {}}
    keys = sorted({(round(r["amp_rad"], 3), r["kp"]) for r in rows})
    for amp, kp in keys:
        grp = [r for r in rows if round(r["amp_rad"], 3) == amp and r["kp"] == kp]
        out["by_amp_kp"][f"amp{amp}_kp{kp:g}"] = {
            k: float(np.nanmedian([g[k] for g in grp]))
            for k in ("rise_s", "settle_s", "overshoot_pct", "sse_rad")}
    return out


def a_t6(run_dir, data, meta, events):
    fs = float(meta["config"]["rate_hz"])
    out = {"segments": {}}
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 8), sharex=True)
    for t0, t1, lab in segments(events, "T6"):
        m = valid(data, seg_mask(data, t0, t1))
        if m.sum() < 500:
            continue
        f, H, coh = frf(data["t_cmd"][m], data["cmd"][m], data["pos"][m], fs)
        mag = 20 * np.log10(np.maximum(np.abs(H), 1e-12))
        # -3 dB bandwidth relative to low-frequency gain
        lowm = (f > 0.2) & (f < 1.0)
        g0 = np.median(mag[lowm]) if lowm.any() else 0.0
        below = np.nonzero((mag < g0 - 3.0) & (f > 1.0))[0]
        bw = float(f[below[0]]) if len(below) else float("nan")
        td = fit_delay(f, H, coh)
        out["segments"][lab] = {"bw_3db_hz": bw, "delay_ms": td * 1e3 if td == td else None,
                                "coh_mean_0p2_20hz": float(np.mean(coh[(f > 0.2) & (f < 20)]))}
        ax1.semilogx(f, mag, label=lab)
        ax2.semilogx(f, np.degrees(np.unwrap(np.angle(H))), label=lab)
    ax1.set_ylabel("|H| [dB]"); ax2.set_ylabel("phase [deg]"); ax2.set_xlabel("f [Hz]")
    ax1.grid(True); ax2.grid(True); ax1.legend(fontsize=6)
    fig.savefig(os.path.join(run_dir, "plot_t6_bode.png"), dpi=120)
    bws = [s["bw_3db_hz"] for s in out["segments"].values() if s["bw_3db_hz"] == s["bw_3db_hz"]]
    tds = [s["delay_ms"] for s in out["segments"].values() if s["delay_ms"]]
    if bws:
        out["bw_3db_hz_median"] = float(np.median(bws))
    if tds:
        out["delay_ms_median"] = float(np.median(tds))
    return out


def a_t7(run_dir, data, meta, events):
    out = {}
    accels = []
    for t0, t1, lab in segments(events, "T7 steps"):
        m = valid(data, seg_mask(data, t0, t1))
        t, vel = data["t_cmd"][m], data["vel"][m]
        if len(t) < 50:
            continue
        dv = np.gradient(signal.savgol_filter(vel, 11, 2), t)
        accels.append({"label": lab, "accel_cap_rad_s2": float(np.percentile(np.abs(dv), 98))})
    out["accel_caps"] = accels
    pts = []
    for t0, t1, lab in segments(events, "T7 sine"):
        m = valid(data, seg_mask(data, t0, t1))
        if m.sum() < 100:
            continue
        fs = float(meta["config"]["rate_hz"])
        f, H, coh = frf(data["t_cmd"][m], data["cmd"][m], data["vel"][m], fs)
        try:
            fx = float(lab.split()[-1].replace("Hz", ""))
            i = np.argmin(np.abs(f - fx))
            pts.append({"f_hz": fx, "gain": float(np.abs(H[i])),
                        "phase_deg": float(np.degrees(np.angle(H[i]))),
                        "coh": float(coh[i])})
        except Exception:
            continue
    out["sine_points"] = pts
    return out


def a_t8(run_dir, data, meta, events):
    out = {}
    iqf = data.get("slow_iqf")
    # electrical step response is under-sampled at 200 Hz control rate; report
    # what the feedback stream shows and rely on cogging pass for ripple.
    for t0, t1, lab in segments(events, "T8 cogging"):
        m = valid(data, seg_mask(data, t0, t1))
        pos, tau = data["pos"][m], data["tau"][m]
        if m.sum() < 200:
            continue
        tau_d = tau - np.median(tau)
        out["cogging"] = {"ripple_nm_p2p": float(np.percentile(tau_d, 98)
                                                 - np.percentile(tau_d, 2)),
                          "ripple_nm_std": float(np.std(tau_d))}
        fig, ax = plt.subplots()
        ax.plot(pos, tau_d, ".", ms=2)
        ax.set_xlabel("position [rad]"); ax.set_ylabel("tau ripple [Nm]")
        fig.savefig(os.path.join(run_dir, "plot_t8_cogging.png"), dpi=120)
    return out or {"note": "no cogging segment found"}


def a_t9(run_dir, data, meta, events, mass=None, radius=None, ledger=None):
    cfg = meta["config"]
    if cfg.get("variant", "pulses") == "decay":
        m = np.isfinite(data["pos"])
        t, pos = data["t_cmd"][m], data["pos"][m]
        if mass is None or radius is None:
            return {"note": "decay variant needs --mass and --radius"}
        # dominant oscillation frequency
        pos_d = pos - np.mean(pos)
        f, P = signal.periodogram(pos_d, 1.0 / np.median(np.diff(t)))
        fpk = float(f[np.argmax(P[1:]) + 1])
        w = 2 * np.pi * fpk
        g = 9.80665
        J_tot = mass * g * radius / w ** 2
        J_a = J_tot - mass * radius ** 2
        return {"osc_freq_hz": fpk, "J_total_kgm2": float(J_tot),
                "J_armature_kgm2": float(J_a)}
    # pulses variant: impulse-momentum per pulse, J = integral(tau_net dt) / dv.
    # Robust to slow/irregular sampling (unlike the dv/dt regression) and masks
    # velocity-saturated pulses (near no-load speed the net torque model is wrong).
    tc, b = 0.0, 0.0
    if ledger and os.path.exists(ledger):
        led = yaml.safe_load(open(ledger)) or {}
        t3 = (led.get("t3") or {}).get("metrics", {})
        tc = float(t3.get("coulomb_nm", 0.0))
        b = float(t3.get("viscous_nm_s_rad", 0.0))
    try:
        sys.path.insert(0, HERE)
        from charlab.models import MODELS
        v_max = MODELS[cfg["model"]].no_load_speed
    except Exception:
        v_max = 45.0
    fin = np.isfinite(data["vel"])
    t, v, cmd = data["t_cmd"][fin], data["vel"][fin], data["cmd"][fin]
    on = np.abs(cmd) > 1e-6
    # pulse boundaries
    edges = np.nonzero(np.diff(on.astype(int)))[0]
    starts = [e + 1 for e in edges if on[e + 1]] if len(edges) else []
    ends = [e + 1 for e in edges if not on[e + 1]] if len(edges) else []
    Js, n_sat = [], 0
    for s in starts:
        e = next((x for x in ends if x > s), None)
        if e is None or e - s < 3:
            continue
        seg = slice(s, e)
        if np.max(np.abs(v[seg])) > 0.7 * v_max:
            n_sat += 1
            continue
        v0 = v[max(0, s - 2)]          # just before the pulse (quiet)
        v1 = v[e - 1]                  # last in-pulse sample
        dvel = v1 - v0
        if abs(dvel) < 0.5:
            continue
        dt_seg = np.diff(t[s - 1:e])   # include the interval into the first sample
        tau_net = (cmd[seg] - tc * np.sign(v[seg]) - b * v[seg])
        impulse = float(np.sum(tau_net * dt_seg[:len(tau_net)]))
        Js.append(impulse / dvel)
    if not Js:
        return {"note": f"no usable pulses (velocity-saturated: {n_sat}) -- "
                        "reduce pulse_tau_nm/pulse_width_s or use SocketCAN"}
    Js = np.array(Js)
    vsc = velocity_scale_check(data)
    out = {"J_armature_kgm2": float(np.median(Js)),
           "J_iqr": [float(np.percentile(Js, 25)), float(np.percentile(Js, 75))],
           "n_pulses_used": int(len(Js)), "n_pulses_saturated": int(n_sat),
           "friction_used": {"coulomb_nm": tc, "viscous": b},
           "method": "impulse-momentum"}
    if n_sat > len(Js):
        out["warning"] = ("most pulses velocity-saturated -- J biased; "
                          "shorten pulse_width_s or lower pulse_tau_nm")
    spread = (np.percentile(Js, 75) - np.percentile(Js, 25)) / max(np.median(np.abs(Js)), 1e-12)
    out["accept_iqr_lt_0p3"] = bool(spread < 0.3)
    if vsc:
        out["velocity_scale_check"] = vsc
        if not vsc["velocity_scale_ok"]:
            out["WARNING_velocity_scale"] = (
                f"integral(v dt)/delta(pos) = {vsc['int_v_over_delta_pos']:.3f}, not 1.0 -- the "
                f"velocity feedback scale is off, so this J is biased. "
                f"J_true = J_measured * {vsc['int_v_over_delta_pos']:.3f} = "
                f"{out['J_armature_kgm2'] * vsc['int_v_over_delta_pos']:.5f} kg-m^2.")
    return out


def a_t14(run_dir, data, meta, events):
    """Fit H(s) = wn^2 e^(-s Td) / (s^2 + 2 z wn s + wn^2) on the PRBS
    segments (frequency domain, coherence-weighted), validate by simulating
    the fitted model on the held-out multisine segment (time-domain NRMSE)."""
    fs = float(meta["config"]["rate_hz"])
    prbs_segs = [s for s in segments(events, "T14 prbs")]
    ms_segs = [s for s in segments(events, "T14 msine")]
    if not prbs_segs:
        return {"note": "no PRBS segments found"}

    # --- frequency-domain fit on concatenated PRBS FRFs
    F, Hm, W = [], [], []
    for t0, t1, _ in prbs_segs:
        m = valid(data, seg_mask(data, t0, t1))
        if m.sum() < 1000:
            continue
        f, H, coh = frf(data["t_cmd"][m], data["cmd"][m], data["pos"][m], fs)
        keep = (f > 0.2) & (f < 40.0) & (coh > 0.6)
        F.append(f[keep]); Hm.append(H[keep]); W.append(coh[keep])
    if not F:
        return {"note": "PRBS segments too short/incoherent"}
    F = np.concatenate(F); Hm = np.concatenate(Hm); W = np.concatenate(W)

    def model_H(p, f):
        wn, z, td = p
        s = 2j * np.pi * f
        return wn ** 2 / (s ** 2 + 2 * z * wn * s + wn ** 2) * np.exp(-s * td)

    def resid(p):
        e = (model_H(p, F) - Hm) * W
        return np.concatenate([e.real, e.imag])

    p0 = [2 * np.pi * 8.0, 0.7, 0.004]
    fit = optimize.least_squares(resid, p0,
                                 bounds=([1.0, 0.05, 0.0], [2 * np.pi * 80, 3.0, 0.05]))
    wn, z, td = fit.x
    out = {"wn_rad_s": float(wn), "f_n_hz": float(wn / (2 * np.pi)),
           "zeta": float(z), "delay_ms": float(td * 1e3),
           "n_freq_points": int(len(F))}

    # ---- structured fit (physically correct for THIS command pattern) -------
    # The manual's op-mode law is  tau = kp*(p_set-p) + kd*(v_set-v) + t_ff.
    # T14/T6/T5 all command v_set = 0, so the kd term acts on the MEASURED
    # velocity only -- there is NO numerator zero and the closed loop is
    #     H(s) = kp / (J*s^2 + (b + kd)*s + kp) * exp(-s*T)
    # (A first attempt used (kd*s+kp) in the numerator -- derivative-on-error.
    #  That is wrong here and inflated J by 1.3-3.2x with a 5-7 ms delay;
    #  disproved 2026-07-21.)
    # kp, kd are commanded and b comes from T3, so J and T are the only free
    # parameters => an inertia estimate from the FRF, to cross-check T9.
    # NOTE: zeta is then NOT free -- it is fixed by (b+kd)/(2*sqrt(kp*J)),
    # which is itself a strong falsifiable check on the whole model.
    kp = float(meta["config"].get("kp", 0.0))
    kd = float(meta["config"].get("kd", 0.0))
    b = 0.0
    ledger = os.path.join(LEDGER_DIR,
                          f"{meta['config']['model']}_{meta['config']['unit']}.yaml")
    if os.path.exists(ledger):
        led = yaml.safe_load(open(ledger)) or {}
        b = float((led.get("t3") or {}).get("metrics", {}).get("viscous_nm_s_rad", 0.0))
    if kp > 0.0 and kd > 0.0:
        def model_struct(p, f):
            J, T = p
            s = 2j * np.pi * f
            return kp / (J * s ** 2 + (b + kd) * s + kp) * np.exp(-s * T)

        def resid_struct(p):
            e = (model_struct(p, F) - Hm) * W
            return np.concatenate([e.real, e.imag])

        fit2 = optimize.least_squares(resid_struct, [kp / (2 * np.pi * 8.0) ** 2, 0.0015],
                                      bounds=([1e-5, 0.0], [10.0, 0.05]))
        J_fit, T_fit = fit2.x
        zeta_implied = (b + kd) / (2.0 * np.sqrt(kp * J_fit))
        J_t9 = None
        if os.path.exists(ledger):
            J_t9 = ((yaml.safe_load(open(ledger)) or {}).get("t9") or {}) \
                .get("metrics", {}).get("J_armature_kgm2")
        out["structured_fit"] = {
            "J_servo_kgm2": float(J_fit), "delay_ms": float(T_fit * 1e3),
            "kp_used": kp, "kd_used": kd, "b_used": b,
            "zeta_implied": float(zeta_implied),
            "zeta_fitted_2pole": float(z),
            "zeta_consistency_pct": float(100 * (zeta_implied / z - 1.0)) if z else None,
            "J_t9_kgm2": float(J_t9) if J_t9 else None,
            "J_servo_over_J_t9": float(J_fit / J_t9) if J_t9 else None,
            "note": "J_servo reproduces the measured closed loop with the COMMANDED kp. "
                    "If zeta_consistency is within ~10% the 2-pole structure is confirmed. "
                    "J_servo/J_t9 != 1 is NOT a fit error: with internal sensors only, "
                    "torque-command scale, kp scale and true inertia are not separately "
                    "identifiable -- only T1 (lever + known masses, an absolute external "
                    "torque reference) can separate them. See actuator_characteristics.md 13.4.",
        }

    # --- time-domain validation on the multisine segment
    if ms_segs:
        t0, t1, _ = ms_segs[0]
        m = valid(data, seg_mask(data, t0 + 2, t1))
        t = data["t_cmd"][m]
        tt = np.arange(t[0], t[-1], 1.0 / fs)
        u = np.interp(tt, t, data["cmd"][m])
        y = np.interp(tt, t, data["pos"][m])
        n_d = int(round(td * fs))
        u_d = np.concatenate([np.full(n_d, u[0]), u[:-n_d]]) if n_d > 0 else u
        sysm = signal.lti([wn ** 2], [1, 2 * z * wn, wn ** 2])
        # center on the segment means (DC gain = 1) and skip the zero-state
        # transient of the simulation before scoring
        u0, y0 = float(np.mean(u)), float(np.mean(y))
        _, y_sim, _ = signal.lsim(sysm, u_d - u0, tt - tt[0])
        y_sim = y_sim + y0
        skip = int(2 * fs)
        nrmse = float(np.sqrt(np.mean((y[skip:] - y_sim[skip:]) ** 2))
                      / max(np.std(y[skip:]), 1e-9))
        out["validation_nrmse"] = nrmse
        out["validation_pass_lt_0p15"] = bool(nrmse < 0.15)
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(tt[:2000], y[:2000], label="hardware")
        ax.plot(tt[:2000], y_sim[:2000], "--", label="fitted model")
        ax.set_xlabel("t [s]"); ax.set_ylabel("pos [rad]"); ax.legend()
        fig.savefig(os.path.join(run_dir, "plot_t14_validation.png"), dpi=120)
    return out


def a_t1s(run_dir, data, meta, events):
    """Torque-command-scale probe. Reads scale_probe.json written by the runner
    and decides between the two hypotheses of actuator_characteristics.md 13.4."""
    p = os.path.join(run_dir, "scale_probe.json")
    if not os.path.exists(p):
        return {"note": "scale_probe.json missing -- run did not complete"}
    rows = json.load(open(p))
    A = [r for r in rows if r["phase"] == "A_current" and r.get("ratio")]
    not_settled = [r for r in rows if r.get("settled") is False]
    B = [r for r in rows if r["phase"] == "B_opmode" and r.get("R")]
    out = {}
    if not_settled:
        out["WARNING_not_settled"] = (
            f"{len(not_settled)}/{len(rows)} bursts had head/tail differing >20% -- the "
            "current had not settled within the pulse. Lengthen pulse_s (watch the speed "
            "trip) or lower the levels; head/tail are both reported per burst.")
    vb = [r.get("vbus_end") for r in rows if r.get("vbus_end") == r.get("vbus_end")]
    if vb:
        out["vbus_end_min"] = float(np.min(vb))
        if np.min(vb) < 44.0:
            out["WARNING_psu_sag"] = (f"VBUS fell to {np.min(vb):.1f} V -- the supply is "
                                      "current-limiting (fold-back). Raise the PSU current "
                                      "limit; results are invalid until it holds 48 V.")
    if A:
        ra = np.array([r["ratio"] for r in A], float)
        out["phase_A_iqf_over_iqref"] = {
            "median": float(np.median(ra)), "min": float(ra.min()),
            "max": float(ra.max()), "n": len(ra),
            "control_pass": bool(abs(np.median(ra) - 1.0) < 0.15)}
    if B:
        rb = np.array([r["R"] for r in B], float)
        R = float(np.median(rb))
        out["phase_B_R"] = {"median": R, "min": float(rb.min()),
                            "max": float(rb.max()), "n": len(rb),
                            "spread_pct": float(100 * (rb.max() - rb.min()) / abs(R))}
        # cross-check against the ledger's J_servo / J_T9 ratio
        ledger = os.path.join(LEDGER_DIR,
                              f"{meta['config']['model']}_{meta['config']['unit']}.yaml")
        ratio = None
        if os.path.exists(ledger):
            led = yaml.safe_load(open(ledger)) or {}
            sf = ((led.get("t14") or {}).get("metrics", {}) or {}).get("structured_fit", {})
            ratio = sf.get("J_servo_over_J_t9")
        out["J_servo_over_J_t9"] = ratio
        if ratio:
            if abs(R - ratio) < 0.15:
                verdict = ("TORQUE-SCALE hypothesis CONFIRMED: R matches J_servo/J_T9, so the "
                           "u16 t_ff scale (t_max in charlab/models.py) is too large by this "
                           "factor. => J_true = J_servo; rescale t_max, then T9/T2/T3 torque "
                           "values all scale by R.")
            elif abs(R - 1.0) < 0.15:
                verdict = ("TORQUE-SCALE hypothesis REJECTED: commanded torque arrives intact, "
                           "so the J gap is a kp-scale effect => J_true = J_T9 and the ACTUAL kp "
                           "is 1/ratio x the commanded value. Rescale kp in the sim accordingly.")
            else:
                verdict = ("INCONCLUSIVE: R is neither ~1 nor ~J_servo/J_T9 -- both scales may be "
                           "off, or the datasheet Kt is wrong. T1 (lever) required.")
            out["verdict"] = verdict
        out["note"] = ("R = iqf*Kt_nominal / tau_commanded. Assumes the datasheet Kt is "
                       "approximately right; a ~10% Kt error cannot explain a 40% R deviation, "
                       "so the verdict is robust to the known Kt ambiguity.")
    return out


ANALYZERS = {"t0": a_t0, "t1": a_t1, "t1s": a_t1s, "t2": a_t2, "t3": a_t3,
             "t4": a_t4, "t5": a_t5, "t6": a_t6, "t7": a_t7, "t8": a_t8,
             "t14": a_t14}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--no-ledger", action="store_true")
    ap.add_argument("--mass", type=float, default=None, help="T9 decay: lever mass [kg]")
    ap.add_argument("--radius", type=float, default=None, help="T9 decay: lever radius [m]")
    args = ap.parse_args()

    run_dir = args.run_dir.rstrip("/")
    data, meta, events = load_run(run_dir)
    cfg = meta["config"]
    test, model, unit = cfg["test"], cfg["model"], cfg["unit"]
    ledger_path = os.path.join(LEDGER_DIR, f"{model}_{unit}.yaml")

    if meta.get("deadline_miss_frac", 0) > 0.01:
        print(f"WARNING: deadline miss fraction {meta['deadline_miss_frac']:.3f} > 1% "
              "-- run validity is questionable")
    if meta.get("tripped"):
        print(f"WARNING: run tripped: {meta.get('trip_reason')}")

    # --- NO-MOTION guard -------------------------------------------------
    # A silently-failed enable (motor accepts commands but stays in Reset) or a
    # latched fault produces a full-length run where nothing moved -- and the
    # per-test analyzers happily emit plausible-looking numbers from noise
    # (three RS06 T7 runs, 2026-07-20: "accel cap 6 rad/s2", gains ~2e-4).
    # Refuse to report metrics for such a run.
    if test not in ("t4",):          # t4 is passive by design
        vel = data.get("vel")
        pos = data.get("pos")
        moved = False
        if vel is not None and np.isfinite(vel).any():
            moved |= float(np.nanmax(np.abs(vel))) > 0.2
        if pos is not None and np.isfinite(pos).any():
            moved |= float(np.nanmax(pos) - np.nanmin(pos)) > 0.02
        if not moved:
            metrics = {"INVALID_NO_MOTION": True,
                       "reason": "motor never moved (max |vel| < 0.2 rad/s and "
                                 "position range < 0.02 rad) -- silent enable "
                                 "failure or latched fault; check events.log, "
                                 "power-cycle the motor and re-run",
                       "vel_max": float(np.nanmax(np.abs(vel))) if vel is not None else None,
                       "pos_range": float(np.nanmax(pos) - np.nanmin(pos)) if pos is not None else None}
            with open(os.path.join(run_dir, "metrics.json"), "w") as f:
                json.dump(metrics, f, indent=2)
            print(json.dumps(metrics, indent=2))
            print("run REJECTED (no motion) -- ledger not updated")
            return 1

    if test in ("t9", "t9c"):
        metrics = a_t9(run_dir, data, meta, events, args.mass, args.radius, ledger_path)
    else:
        metrics = ANALYZERS[test](run_dir, data, meta, events)

    with open(os.path.join(run_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))

    if not args.no_ledger:
        os.makedirs(LEDGER_DIR, exist_ok=True)
        led = {}
        if os.path.exists(ledger_path):
            led = yaml.safe_load(open(ledger_path)) or {}
        led.setdefault("model", model)
        led.setdefault("unit", unit)
        led[test] = {"metrics": metrics, "run": os.path.basename(run_dir),
                     "analyzed_utc": datetime.now(timezone.utc).isoformat(),
                     "tripped": bool(meta.get("tripped", False))}
        with open(ledger_path, "w") as f:
            yaml.safe_dump(led, f, sort_keys=False)
        print(f"ledger updated: {ledger_path}")


if __name__ == "__main__":
    sys.exit(main())
