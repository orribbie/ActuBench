"""Export a fitted actubench params file for simulation (MuJoCo / Isaac / custom).

    actubench export --params out/rs03/rs03_A3_none_s0.json [--session 2026-09-08]
                            [--out-dir out/export]

Writes <out-dir>/<motor>_<variant>.json (machine-readable) and <motor>_<variant>_SIM.md (short
integration note with the numbers filled in).

What transfers to the robot and what does not:
  * armature, friction (Fc, Fs, vs, b, load gains), delay, torque scale r  -> actuator properties
  * zero offsets delta and tip-radius scales s                             -> bench-only nuisance
The torque scale r (true torque per firmware torque unit, ~1/K) multiplies the WHOLE firmware PD
output, so in simulation both kp and kd of the policy's PD must be multiplied by r (and the torque
limit becomes r * tau_fw_max).
"""

from __future__ import annotations

import argparse
import json
import os

from .config import OUT_DIR
from .model import delay_text, PARAMS_FORMAT, load_params

EXPORT_FORMAT = "actubench-export-v1"


def pick_session(doc: dict, session: str | None):
    """Torque scale to recommend: an explicit session, else the latest session with an r."""
    vals = doc["values"]
    r_by_session = {k[2:-1]: v for k, v in vals.items() if k.startswith("r[")}
    for s, ref in (doc.get("r_tie") or {}).items():
        if ref in r_by_session:
            r_by_session.setdefault(s, r_by_session[ref])
    if "r" in vals:                                     # global scale (A0)
        return "global", float(vals["r"]), r_by_session or {"global": float(vals["r"])}
    if session:
        if session not in r_by_session:
            raise KeyError(f"session {session} not in params (have {sorted(r_by_session)})")
        return session, float(r_by_session[session]), r_by_session
    latest = sorted(r_by_session)[-1]
    return latest, float(r_by_session[latest]), r_by_session


def build_export(doc: dict, session: str | None = None) -> dict:
    if doc.get("format") != PARAMS_FORMAT:
        raise ValueError("not an actubench params file (BAM files: score them with actubench.evaluate)")
    v = doc["values"]
    sess, r, r_all = pick_session(doc, session)
    tau_fw = float(doc["tau_fw_max"])
    Fs = v["Fc"] + v["dFs"]
    flags = doc["flags"]
    out = {
        "format": EXPORT_FORMAT,
        "motor": doc["motor"],
        "variant": doc["variant"],
        "variant_doc": doc.get("variant_doc", ""),
        "source_params": os.path.basename(doc.get("_path", "")),
        "fit_summary": {k: doc.get("fit", {}).get(k) for k in
                        ("holdout", "scores", "best_train_objective", "generations", "seed")},
        "actuator": {
            "armature_kgm2": v["armature"],
            "command_delay_s": v["delay"],
            "command_delay": delay_text(doc),
            "tau_fw_max_firmware_units": tau_fw,
            "torque_scale_session": sess,
            "torque_scale_r": r,
            "torque_scale_r_all_sessions": r_all,
            "K_equivalent": 1.0 / r,
            "control_law": "tau = r * clip(kp*(q_goal(t-delay) - q) - kd*dq, +/-tau_fw_max)",
        },
        "friction": {
            "coulomb_Fc": v["Fc"],
            "static_Fs": Fs if flags.get("stribeck") else v["Fc"],
            "stribeck_vs": v["vs"] if flags.get("stribeck") else None,
            "stribeck_alpha": v["alpha"] if flags.get("stribeck") else None,
            "viscous_b": v["b"],
            "k_gravity": v["k_g"] if flags.get("load") else 0.0,
            "k_radial": v["k_r"] if flags.get("load") else 0.0,
            "k_motor": v["k_m"] if flags.get("load") else 0.0,
            "c_load_static": v["c_ls"] if flags.get("load_static") else 0.0,
            "torque_off_scale": v.get("foff", 1.0),
            "budget": "F(dq) = Fc + L + b|dq| + (Fs - Fc + c_ls*L)*exp(-(|dq|/vs)^alpha), "
                      "L = k_g|tau_gravity| + k_r*W_radial + k_m|tau_motor|; friction = "
                      "-sign(tau_stop)*min(|tau_stop|, F), tau_stop = J dq/h + tau_net",
        },
        "mujoco": {
            "joint.armature": v["armature"],
            "joint.damping": v["b"],
            "joint.frictionloss": v["Fc"],
            "joint.frictionloss_breakaway_alternative": Fs if flags.get("stribeck") else v["Fc"],
            "position_actuator.kp_scale": r,
            "position_actuator.kv_scale": r,
            "actuator.forcerange": [-r * tau_fw, r * tau_fw],
            "note": "multiply BOTH the policy kp and kd by r; load-dependent and Stribeck terms "
                    "have no native MuJoCo equivalent (see the _SIM.md note)",
        },
        "bench_only": {k: val for k, val in v.items() if k.startswith(("delta", "s["))},
    }
    return out


NOTE = """# {motor} {variant} -- simulation integration note

Source: `{src}`  ({variant_doc})

## Numbers

| quantity | value | MuJoCo |
|---|---|---|
| armature (reflected rotor inertia, output side) | {arm:.5f} kg.m^2 | `joint armature` |
| viscous b | {b:.4f} N.m.s/rad | `joint damping` |
| Coulomb Fc (sliding) | {Fc:.4f} N.m | `joint frictionloss` |
| static breakaway Fs | {Fs:.4f} N.m | (no native equivalent) |
| Stribeck vs / alpha | {vs} / {alpha} | - |
| load gains k_g / k_r / k_m | {kg:.4f} / {kr:.5f} N.m/N / {km:.4f} | - |
| command delay | {delay} | action delay in the env |
| torque scale r (session {sess}) | {r:.4f} (K = {K:.4f}) | multiply kp AND kd by r |
| firmware torque limit | {tau:.0f} firmware units = {tau_true:.1f} N.m true | `forcerange` |

## How to use

1. **Actuator.** The drive computes `u = kp (q_goal - q) - kd dq` in firmware torque units, clips it
   at +/-{tau:.0f} and produces a TRUE torque `r * u`. In MuJoCo use a position actuator (or a motor
   actuator with your own PD) with `kp_sim = r * kp`, `kv_sim = r * kd` and
   `forcerange = +/-{tau_true:.1f}`. Scale kd as well as kp. Unless your recordings reached the limit
   (`actubench check` says so), it is an assumption: prefer the manufacturer's peak torque.
2. **Inertia and friction.** Set `armature`, `damping = b` and `frictionloss = Fc` on the joint.
   MuJoCo's frictionloss is one constant (no separate breakaway), so it cannot reproduce stiction
   Fs > Fc or the load-dependent terms (`actubench.actuator` has the full model). If stick/slip
   matters (drops, very low gains, holding poses), apply the friction budget yourself through `qfrc_applied` with the formula in the
   JSON (`friction.budget`), evaluated each physics step, and set `frictionloss = 0`.
   A cheap compromise for the load terms: add `k_g * |typical gravity torque| + k_r * W` for the
   joint to `frictionloss`.
3. **Delay.** Apply the goal late by this much ({delay}). It's usually negligible at a 20-50 Hz policy.
4. **Torque readings.** Do not use r to convert the torque the drive REPORTS. On the Robstride drives
   we measured, the reading missed most of the torque that accelerates the rotor during fast motion. It
   was only usable when the joint was nearly still, and its scale then differed from 1/r.
5. **Bench-only values** (`bench_only` in the JSON: per-mounting zero offsets delta, tip-radius
   scales s) describe the pendulum rig, not the actuator. Do not transfer them.
"""


def write_export(params_path: str, out_dir: str | None = None, session: str | None = None):
    doc = load_params(params_path)
    doc["_path"] = os.path.abspath(params_path)
    ex = build_export(doc, session)
    out_dir = out_dir or os.path.join(OUT_DIR, "export")
    os.makedirs(out_dir, exist_ok=True)
    base = f"{ex['motor']}_{ex['variant']}"
    jpath = os.path.join(out_dir, base + ".json")
    with open(jpath, "w") as f:
        json.dump(ex, f, indent=1)
    a, fr = ex["actuator"], ex["friction"]
    md = NOTE.format(
        motor=ex["motor"], variant=ex["variant"], src=os.path.basename(doc["_path"]), variant_doc=ex["variant_doc"],
        arm=a["armature_kgm2"], b=fr["viscous_b"], Fc=fr["coulomb_Fc"], Fs=fr["static_Fs"],
        vs=f"{fr['stribeck_vs']:.3f} rad/s" if fr["stribeck_vs"] is not None else "-",
        alpha=f"{fr['stribeck_alpha']:.2f}" if fr["stribeck_alpha"] is not None else "-",
        kg=fr["k_gravity"], kr=fr["k_radial"], km=fr["k_motor"],
        delay=a["command_delay"], sess=a["torque_scale_session"],
        r=a["torque_scale_r"], K=a["K_equivalent"], tau=a["tau_fw_max_firmware_units"],
        tau_true=a["torque_scale_r"] * a["tau_fw_max_firmware_units"])
    mpath = os.path.join(out_dir, base + "_SIM.md")
    with open(mpath, "w") as f:
        f.write(md)
    return jpath, mpath


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--params", required=True, action="append",
                    help="actubench params JSON (repeatable)")
    ap.add_argument("--session", default=None,
                    help="session whose torque scale to recommend (default: latest)")
    ap.add_argument("--out-dir", default=None, help="default out/export")
    a = ap.parse_args(argv)
    for p in a.params:
        j, m = write_export(p, a.out_dir, a.session)
        print(f"[export] {p}\n   -> {j}\n   -> {m}")


if __name__ == "__main__":
    main()
