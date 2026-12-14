"""Regenerate the README figures from the bundled logs and held-out fits.

    python scripts/make_figures.py            # needs matplotlib and pillow
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                              # noqa: E402
import numpy as np                                           # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from actubench.config import load_config                     # noqa: E402
from actubench.data import load_logs                         # noqa: E402
from actubench.evaluate import simulate_params               # noqa: E402
from actubench.model import load_params                      # noqa: E402

BLUE, ORANGE, INK, INK2, GRID, SHADE = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df", "#f3f2ee"
DASH = (0, (5, 2))
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "font.size": 12, "axes.titlesize": 13,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelcolor": INK2,
    "axes.edgecolor": GRID, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
    "grid.color": GRID, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False})


def simulate(motor, log_name, fits):
    cfg = load_config(motor)
    log = next(l for l in load_logs(cfg) if log_name in l.name)
    sims = [np.degrees(simulate_params(cfg, load_params(f"{ROOT}/models/heldout/{f}.json"), [log])[0][:, 0])
            for f in fits]
    return log, np.degrees(log.q), sims


def err(a, b):
    return np.mean(np.abs(a - b))


def bars():
    r = json.load(open(f"{ROOT}/docs/results.json"))
    h, loco, el05 = r["heldout"], r["rs03_each_load_mean"], r["el05_each_load_mean"]
    tests = [("RS03\neach load held out", loco["A0"], loco["A5"]),
             ("RS03\nkp 25 held out", h["rs03 A0 kp25"]["error_deg"], h["rs03 A5 kp25"]["error_deg"]),
             ("RS06\n200 mm arm", h["rs06 A0 arm200mm"]["error_deg"], h["rs06 A6 arm200mm"]["error_deg"]),
             ("RS06\n0.927 kg at 200 mm", h["rs06 A0 load0.927_arm200mm"]["error_deg"],
              h["rs06 A6 load0.927_arm200mm"]["error_deg"]),
             ("EL05\neach load held out", el05["A0"], el05["A7"]),
             ("EL05\nkp 25 held out", h["el05 A0 kp25"]["error_deg"], h["el05 A7 kp25"]["error_deg"])]
    fig, ax = plt.subplots(figsize=(14, 4.8))
    for j, (col, lab) in enumerate([(BLUE, "BAM-style baseline"), (ORANGE, "ActuBench")]):
        x = np.arange(len(tests)) + (j - 0.5) * 0.37
        v = [t[1 + j] for t in tests]
        ax.bar(x, v, 0.35, color=col, label=lab)
        for xi, vi in zip(x, v):
            ax.text(xi, vi + 0.03, f"{vi:.2f}°", ha="center", fontsize=11, color=INK)
    ax.set_xticks(range(len(tests)), [t[0] for t in tests])
    ax.set_ylabel("mean angle error, deg"); ax.set_ylim(0, 2.05); ax.grid(axis="x", visible=False)
    ax.set_title("Error on loads, gains and arm lengths left out of the fit (lower is better)", pad=14)
    ax.legend(loc="upper right")
    fig.savefig(f"{ROOT}/assets/heldout_error.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def traces():
    cases = [("rs06", "2026-09-24_190230", ["rs06_A0_arm200mm_s0", "rs06_A6_arm200mm_s1"],
              "RS06, 1.14 kg at 200 mm: lift, then release"),
             ("rs06", "2026-09-24_190202", ["rs06_A0_arm200mm_s0", "rs06_A6_arm200mm_s1"],
              "RS06, 1.14 kg at 200 mm: multi-sine"),
             ("rs03", "lift_and_drop_kp25_m0.927", ["rs03_A0_load0.927_s0", "rs03_A5_load0.927_s0"],
              "RS03, 0.927 kg: lift, then release"),
             ("rs03", "sin_time_square_kp25_m2.29", ["rs03_A0_load2.29_s0", "rs03_A5_load2.29_s0"],
              "RS03, 2.29 kg: fast chirp"),
             ("el05", "lift_and_drop_kp25_m0.244", ["el05_A0_load0.244_s0", "el05_A7_load0.244_s0"],
              "EL05, 0.244 kg: lift, then release"),
             ("el05", "lift_and_drop_kp25_m0.584", ["el05_A0_load0.584_s0", "el05_A7_load0.584_s0"],
              "EL05, 0.584 kg: lift, then release (ActuBench is worse here)")]
    fig, axes = plt.subplots(3, 2, figsize=(13.5, 12))
    for ax, (motor, name, fits, title) in zip(axes.flat, cases):
        log, q, (base, ours) = simulate(motor, name, fits)
        if not log.te.all():
            ax.axvspan(log.t[np.argmin(log.te)], log.t[-1], color=SHADE, zorder=0)
        ax.plot(log.t, q, color=INK, lw=2.4, label="measured")
        ax.plot(log.t, base, color=BLUE, lw=1.8, ls=DASH, label="BAM-style baseline")
        ax.plot(log.t, ours, color=ORANGE, lw=1.8, label="ActuBench")
        ax.set_title(f"{title}\nerror {err(base, q):.2f}° → {err(ours, q):.2f}°", fontsize=12)
        ax.set_xlim(0, log.t[-1])
        print(f"  {title}: {err(base, q):.2f} -> {err(ours, q):.2f}")
    for ax in axes[-1]: ax.set_xlabel("time, s")
    for ax in axes[:, 0]: ax.set_ylabel("arm angle, deg")
    hs = axes[0, 0].get_lines() + [plt.Rectangle((0, 0), 1, 1, color=SHADE)]
    fig.legend(hs, [l.get_label() for l in hs[:3]] + ["torque off"], loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.03, 1, 1), h_pad=2.2)
    fig.savefig(f"{ROOT}/assets/heldout_traces.png", dpi=130, bbox_inches="tight"); plt.close(fig)


def animation(fps=20, t0=1.5):
    log, q, (base, ours) = simulate("rs06", "2026-09-24_190230", ["rs06_A0_arm200mm_s0", "rs06_A6_arm200mm_s1"])
    idx = np.arange(int(t0 / 0.004), len(log.t), int(round(250 / fps)))
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 4.3), gridspec_kw={"width_ratios": [1, 1.35]})
    a.set_aspect("equal"); a.axis("off"); a.set_xlim(-1.3, 1.3); a.set_ylim(-1.35, 0.55)
    style = [(base, BLUE, 3, "o", 15, 2), (ours, ORANGE, 3, "o", 15, 3), (q, INK, 5, "o", 22, 1)]
    arms = [a.plot([], [], color=c, lw=lw, marker=mk, ms=ms, markevery=[1], mfc=c if c == INK else "white",
                   mew=3, zorder=z)[0] for _, c, lw, mk, ms, z in style]
    a.plot(0, 0, "o", ms=30, color="#8a8984", zorder=4)
    a.text(0, 0.28, "RS06, 1.14 kg on a 200 mm arm", ha="center", fontsize=11, color=INK)
    note = a.text(0, 0.42, "", ha="center", fontsize=11, color=INK2)
    off = log.t[np.argmin(log.te)]
    b.axvspan(off, log.t[-1], color=SHADE, zorder=0)
    lines = [b.plot([], [], color=c, lw=2.4 if c == INK else 1.9, ls=DASH if c == BLUE else "-", label=l)[0]
             for (c, l) in ((INK, "measured"), (BLUE, "BAM-style baseline"), (ORANGE, "ActuBench"))]
    b.set_xlim(t0, log.t[-1]); b.set_ylim(-95, 78); b.set_xlabel("time, s"); b.set_ylabel("arm angle, deg")
    b.text(off + 0.08, -88, "torque off: free swing", fontsize=10, color=INK2)
    b.set_title("Both models were fitted on a 100 mm arm only", fontsize=12)
    b.legend(loc="upper right", fontsize=9, ncol=1)
    fig.tight_layout()

    def draw(n):
        k = idx[min(n, len(idx) - 1)]
        for arm, (th, *_rest) in zip(arms, style):
            x = np.radians(th[k]); arm.set_data([0, np.sin(x)], [0, -np.cos(x)])
        for ln, th in zip(lines, (q, base, ours)): ln.set_data(log.t[:k + 1], th[:k + 1])
        note.set_text("motor holding" if log.te[k] else "released")
        return arms + lines + [note]
    FuncAnimation(fig, draw, frames=len(idx) + fps).save(f"{ROOT}/assets/free_swing.gif", writer=PillowWriter(fps=fps), dpi=85)
    draw(int((3.2 - t0) * fps)); fig.savefig("/tmp/gif_frame.png", dpi=85); plt.close(fig)


if __name__ == "__main__":
    os.makedirs(f"{ROOT}/assets", exist_ok=True)
    bars(); traces(); animation()
