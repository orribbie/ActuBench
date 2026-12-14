"""The report `actubench identify` writes: what was chosen, how good it is, and what to distrust."""

from __future__ import annotations

import os

import numpy as np

from .data import parse_holdout
from .model import delay_text

UNITS = {
    "armature": ("Reflected rotor inertia", "kg·m²"), "delay": ("Command delay", ""),
    "Fc": ("Sliding friction", "N·m"), "dFs": ("Breakaway friction above sliding", "N·m"),
    "vs": ("Speed where breakaway fades", "rad/s"), "b": ("Viscous friction", "N·m·s/rad"),
    "k_g": ("Extra friction per N·m of gravity torque", "–"), "k_r": ("Extra friction per N on the bearing", "N·m/N"),
    "k_m": ("Extra friction per N·m of motor torque", "–"), "foff": ("Friction multiplier with torque off", "–"),
    "r": ("True torque per commanded N·m", "–"),
}
BLUE, ORANGE, INK, GRID, SHADE = "#2a78d6", "#eb6834", "#0b0b0b", "#e4e3df", "#f3f2ee"


def nice(spec):
    kind, _, arg = spec.partition(":")
    if kind == "config":
        m, L = arg.split("@")[:2]
        return f"{float(m):g} kg at {float(L) * 1000:g} mm"
    return f"{float(arg) * 1000:g} mm arm" if kind == "length" else spec.replace(":", " ")


def figures(idf, folder):
    try:
        import matplotlib
    except ImportError:
        return []
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .evaluate import simulate_params
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": GRID, "axes.grid": True, "grid.color": GRID,
                         "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "axes.titlelocation": "left"})
    H = idf.holdouts
    kinds = [k for k in ("driven", "drops") if idf.mean("baseline", k) is not None]
    y = np.arange(len(H))[::-1]
    fig, axes = plt.subplots(1, len(kinds), figsize=(5.2 * len(kinds) + 1.2, 0.62 * len(H) + 1.5), sharey=True, squeeze=False)
    for ax, kind in zip(axes[0], kinds):
        for off, key, col, lab in ((0.19, "baseline", BLUE, "plain friction"), (-0.19, idf.label, ORANGE, "chosen model")):
            v = [idf.errors[key][h][kind] for h in H]
            ax.barh(y + off, [x or 0 for x in v], 0.35, color=col, label=lab)
            for yi, vi in zip(y + off, v):
                if vi is not None:
                    ax.text(vi, yi, f" {vi:.2f}°", va="center", fontsize=9.5)
        ax.set_title("motor driving" if kind == "driven" else "free drops, motor off", fontsize=11)
        ax.set_xlabel("mean angle error, degrees"); ax.grid(axis="y", visible=False); ax.margins(x=0.16)
    axes[0, 0].set_yticks(y, [nice(h) for h in H])
    fig.tight_layout()
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.savefig(os.path.join(folder, "error.png"), dpi=130, bbox_inches="tight"); plt.close(fig)

    # One recording per motion, each predicted by the fit that never saw its load.
    picks = []
    usable = [l for l in idf.work if not l.exclude and not l.bifurcation]
    for name in sorted({l.trajectory for l in usable}):
        c = [l for l in usable if l.trajectory == name and any(parse_holdout(h)(l) for h in H)]
        if c:
            G = sorted({l.mass * l.length for l in c})
            c = [l for l in c if l.mass * l.length == G[len(G) // 2]]
            picks.append(sorted(c, key=lambda l: l.kp)[len(c) // 2])
    picks = picks[:4]
    fig, axes = plt.subplots(len(picks), 1, figsize=(9, 2.7 * len(picks)), squeeze=False)
    for ax, l in zip(axes[:, 0], picks):
        h = next(h for h in H if parse_holdout(h)(l))
        if not l.te.all():
            ax.axvspan(l.t[np.argmin(l.te)], l.t[-1], color=SHADE, zorder=0)
        ax.plot(l.t, np.degrees(l.q), color=INK, lw=2.2, label="measured")
        errs = []
        for key, col, ls, lab in (("baseline", BLUE, (0, (5, 2)), "plain friction"), (idf.label, ORANGE, "-", "chosen model")):
            q = simulate_params(idf.cfg, idf.docs[key, h], [l])[0][:, 0]
            errs.append(np.degrees(np.abs(q - l.q).mean()))
            ax.plot(l.t, np.degrees(q), color=col, ls=ls, lw=1.6, label=lab)
        ax.set_title(f"{l.trajectory}, {l.mass:g} kg at {l.length * 1000:g} mm, kp {l.kp:g}: "
                     f"{errs[0]:.2f}° → {errs[1]:.2f}°", fontsize=10.5)
        ax.set_ylabel("deg"); ax.set_xlim(0, l.t[-1])
    axes[-1, 0].set_xlabel("time, s (shaded: torque off)")
    axes[0, 0].legend(fontsize=9, ncol=3)
    fig.tight_layout(); fig.savefig(os.path.join(folder, "traces.png"), dpi=130); plt.close(fig)
    return ["error.png", "traces.png"]


def write_report(idf, doc, final):
    from .identify import EFFECTS, FRICTION, relative
    score = idf.score(idf.label)
    P, C = idf.errors["baseline"], idf.errors[idf.label]
    deg = lambda x: "–" if x is None else f"{x:.2f}°"        # noqa: E731
    o = [f"# {idf.cfg.motor}", ""]
    if doc["identify"]["quick"]:
        o += ["> Made with `--quick`: one seed and a small search. Run without it before using the numbers.", ""]
    what = [FRICTION[idf.friction][1]] + [EFFECTS[e][1] for e in idf.effects]
    better = (f"{(1 - score) * 100:.0f}% lower than" if score < 1 - idf.margin else "about the same as")
    o += [f"**Chosen model:** {'; '.join(what)}.", "",
          f"**Error on recordings left out of the fit:** {better} with plain sliding and viscous friction. "
          "This compares each condition with plain friction and counts driven motion and drops "
          + ("equally." if idf.drop_weight == 0.5 else f"{1 - idf.drop_weight:.0%} to {idf.drop_weight:.0%}."), ""]
    figs = figures(idf, idf.dir)
    o += ["| Left out | Driving: plain | Driving: chosen | Drops: plain | Drops: chosen |", "|---|---|---|---|---|"]
    o += [f"| {nice(h)} | {deg(P[h]['driven'])} | {deg(C[h]['driven'])} | {deg(P[h]['drops'])} | {deg(C[h]['drops'])} |"
          for h in idf.holdouts]
    o += ["| **Mean** | " + " | ".join(f"**{deg(idf.mean(m, k))}**" for k in ("driven", "drops") for m in ("baseline", idf.label)) + " |", ""]
    if final:
        o += [f"**Final test** ({nice(idf.final_test)}, {final['n']} recordings that no fit or decision used): driving "
              f"{deg(final['baseline']['driven'])} → {deg(final['chosen']['driven'])}, drops "
              f"{deg(final['baseline']['drops'])} → {deg(final['chosen']['drops'])}.", ""]
    else:
        o += ["The model was chosen using these same tests, so expect somewhat larger errors on new data. "
              "`--final-test` gives an unbiased number.", ""]
    if figs:
        o += ["![Error on left-out recordings](error.png)", "", "![Measured and predicted motion](traces.png)", ""]

    o += ["## Parameters", "", "The range is over the fits with one condition left out. A wide range means these recordings "
          "don't pin the value down.", "", "| Parameter | Value | Range | Unit |", "|---|---|---|---|"]
    loose, edge = [], []
    for name in [n for n in doc["values"] if n.split("[")[0] in UNITS]:
        label, unit = UNITS[name.split("[")[0]]
        v = doc["values"][name]
        if name == "delay":
            texts = [delay_text({**doc, "values": {"delay": x}}) for x in (v, *idf.spread(name))]
            o.append(f"| {label} | {texts[0]} | " + (texts[1] if texts[1] == texts[2] else f"{texts[1]} to {texts[2]}") + " | |")
            continue
        if name not in doc["free"]:
            if name.split("[")[0] == "r":
                o.append(f"| {label} {name[1:]} | {v:.3f} | from sweeps | {unit} |")
            continue
        lo, hi = idf.spread(name)
        L, U = doc["bounds"][name]
        show = lambda x: "≈ 0" if L == 0 and x < 0.002 * U else f"{x:.3g}"   # noqa: E731
        o.append(f"| {label}{' ' + name[1:] if '[' in name else ''} | {show(v)} | "
                 + (f"{show(lo)} to {show(hi)}" if show(lo) != show(hi) else show(lo)) + f" | {unit} |")
        if name.split("[")[0] in ("armature", "Fc", "r") and (hi - lo) > 0.5 * abs(v):
            loose.append(label.lower())
        if v > U - 0.01 * (U - L) or (L > 0 and v < L + 0.01 * (U - L)):
            edge.append(f"{label.lower()} ({v:.3g}, allowed {L:g} to {U:g})")

    o += ["", "## What to check", ""]
    tips = []
    if score > 1 - idf.margin:
        tips.append("Nothing beat plain friction on recordings the fit hadn't seen. That may be all this motor needs, "
                    "or the loads were too light to show more.")
    elif idf.mean("baseline", "drops") is not None:
        for kind, text in (("driven", "while the motor is driving"), ("drops", "in free drops")):
            r = relative(C, P, 0.0 if kind == "driven" else 1.0)
            if r > 1 - idf.margin:
                tips.append(f"There's no real gain {text}. The improvement is all in the other kind of motion.")
    if edge:
        tips.append("These values ran into the edge of their allowed range: " + ", ".join(edge) +
                    ". Widen `bounds` in the config and run again.")
    if loose:
        tips.append("Poorly pinned down: " + ", ".join(loose) + ". More weights or a second arm length usually help.")
    for kind, text in (("driven", "driven motion"), ("drops", "drops")):
        e = {h: C[h][kind] for h in idf.holdouts if C[h][kind] is not None}
        if len(e) < 3:
            continue
        worst = max(e, key=e.get)
        if e[worst] < 2 * np.median(list(e.values())):
            continue
        loads = [h for h in idf.holdouts if h.startswith("config")]
        heavy = worst in loads and worst == max(loads, key=lambda h: np.prod([float(x) for x in h[7:].split("@")[:2]]))
        tips.append(f"For {text}, {nice(worst)} is much worse than the rest. " + (
            "It's the heaviest load, so the fit had to extrapolate to reach it. Don't trust the model beyond the "
            "loads you recorded." if heavy else "Check those recordings first."))
    if any(idf.cfg.session_r(l.session) is None for l in idf.work):
        tips.append("The torque scale was fitted without slow sweeps. It trades off against friction, so measure it "
                    "if you can (`actubench scale`).")
    if len({l.length for l in idf.work}) < 2:
        tips.append("Only one arm length was used, so bearing load and torque can't be told apart.")
    tips.append("`delta[...]` values in the model file are encoder zero errors of your bench, not motor properties.")
    o += [f"- {t}" for t in tips]
    o += ["", "## Use it", "", "```python", "from actubench.actuator import Actuator",
          f'motor = Actuator.load("models/{idf.cfg.motor}.json")', "```", "",
          f"MuJoCo values: `actubench export --params models/{idf.cfg.motor}.json`", ""]
    path = os.path.join(idf.dir, "report.md")
    with open(path, "w") as f:
        f.write("\n".join(o))
    return path
