"""Start a new motor: writes configs/<name>.json and makes data/<name>/.

    actubench new mymotor --peak-torque 12 --inertia 0.01
    actubench new mymotor --peak-torque 12 --rotor-inertia 1.2e-4 --gear 9 --driver-template

--peak-torque is the torque limit set in the drive, at the output. The inertia only has to be right
within a factor of five; it sets where the search starts.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil

from .config import dump_config, workspace


def make_config(name, peak, inertia, rate=250.0, rated=None):
    r = lambda x: float(f"{x:.3g}")                          # noqa: E731
    return {
        "motor": name,
        "comment": "Keys starting with 'comment' are ignored. See docs/your-actuator.md.",
        "data_dir": f"data/{name}",
        "dt": r(1 / rate),
        "tau_fw_max": peak,
        **({"rated_torque": rated} if rated else {}),
        "armature_nominal": r(inertia),
        "sessions": {},
        "comment_sessions": "Torque scale per recording date, written by `actubench scale --write`. Missing dates are fitted.",
        "bifurcation": {},
        "comment_bifurcation": "Drops too close to call, as {file-name prefix: reason}. `actubench check` suggests them.",
        "exclude": {},
        "guards": {"max_error": 1.2, "max_angle": 1.9, "max_temp": 70.0},
        "bounds": {
            "armature": [r(inertia / 5), r(inertia * 5)], "Fc": [0.0, r(0.08 * peak)], "dFs": [0.0, r(0.08 * peak)],
            "b": [0.0, r(0.02 * peak)], "r": [0.5, 2.0]},
        "init": {"armature": r(inertia), "Fc": r(0.01 * peak), "dFs": r(0.005 * peak), "b": r(0.002 * peak)},
    }


def main(argv=None):
    ap = argparse.ArgumentParser(prog="actubench new", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name")
    ap.add_argument("--peak-torque", type=float, required=True, help="the drive's torque limit at the output [N.m]")
    ap.add_argument("--rated-torque", type=float, default=None, help="continuous torque [N.m], used by `plan`")
    ap.add_argument("--inertia", type=float, default=None, help="rotor inertia seen at the output [kg.m^2]")
    ap.add_argument("--rotor-inertia", type=float, default=None, help="rotor inertia at the rotor [kg.m^2]")
    ap.add_argument("--gear", type=float, default=1.0, help="gear ratio, used with --rotor-inertia")
    ap.add_argument("--rate", type=float, default=250.0, help="command and logging rate [Hz]")
    ap.add_argument("--driver-template", action="store_true", help="also write drivers/<name>.py to fill in")
    ap.add_argument("--force", action="store_true", help="overwrite an existing config")
    a = ap.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]*", a.name):
        raise SystemExit("use letters, digits and dashes in the name")
    inertia = a.inertia if a.inertia else (a.rotor_inertia or 0) * a.gear ** 2
    if inertia <= 0:
        raise SystemExit("give --inertia, or --rotor-inertia with --gear (datasheets list one of them)")
    root = workspace(new=True)
    path = os.path.join(root, "configs", f"{a.name}.json")
    if os.path.exists(path) and not a.force:
        raise SystemExit(f"{path} already exists (use --force to replace it)")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    os.makedirs(os.path.join(root, "data", a.name), exist_ok=True)
    dump_config(make_config(a.name, a.peak_torque, inertia, a.rate, a.rated_torque), path)
    print(f"wrote {path}")
    if a.driver_template:
        out = os.path.join(root, "drivers", f"{a.name}.py")
        if os.path.exists(out):
            print(f"kept the existing {out}")
        else:
            os.makedirs(os.path.dirname(out), exist_ok=True)
            shutil.copy(os.path.join(os.path.dirname(__file__), "drivers", "template.py"), out)
            print(f"wrote {out}")
    print(f"next: actubench plan --motor {a.name} --masses 0 0.5 1 2 --lengths 0.1 0.2")


if __name__ == "__main__":
    main()
