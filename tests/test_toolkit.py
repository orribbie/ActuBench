"""The parts people use with their own motor: recorder safety, sweeps, checks, imports.

Everything runs on the simulated motor, so no hardware is needed.
"""
import json
import os
import shutil
import tempfile
from types import SimpleNamespace

import numpy as np

from _common import Checker

from actubench import importer, scale
from actubench.check import check
from actubench.config import dump_config, load_config
from actubench.data import load_logs
from actubench.drivers import load_driver
from actubench.drivers.simulated import TRUE
from actubench.fit import run_cma
from actubench.identify import conditions, relative, substeps_for
from actubench.motions import MAX_SPEED, MOTIONS, SlowSweep
from actubench.new import make_config
from actubench.record import Abort, Recorder, save

RIG = dict(mass=1.0, arm_mass=0.02, length=0.1, tip_inertia=0.0008)


def raises(error, f):
    try:
        f()
    except error as e:
        return str(e) or True
    return False


def recorder(zero=0.0, **kw):
    d = load_driver("simulated", {**RIG, "zero": zero, **kw})
    d.stops = 0
    stop = d.stop
    d.stop = lambda: (setattr(d, "stops", d.stops + 1), stop())
    return d, Recorder(d, 0.004, zero, log=lambda *_: None)


def main():
    ck = Checker("test_toolkit")

    # --- recorder -------------------------------------------------------------------------------
    for name, motion in MOTIONS.items():
        d, r = recorder(zero=0.3)
        e, why = r.run(motion, name, 15.0, 0.6)
        q = np.array([x["position"] for x in e])
        ck.check(f"{name}: full recording, angle measured from hanging, torque off at the end",
                 why is None and len(e) >= 1499 and abs(q[0]) < 0.05 and d.stops == 1 and d.cmd == (0, 0, 0))
    d, r = recorder()
    _, why = r.run(MOTIONS["up_and_down"], "up_and_down", 0.2, 0.6)
    ck.check("weak gains: stops on tracking error and cuts torque", "tracking" in str(why) and d.stops == 1, str(why))
    d, r = recorder()
    d.max_speed = 5.0
    _, why = r.run(MOTIONS["sin_time_square"], "sin_time_square", 40.0, 0.6)
    ck.check("speed limit follows what the drive can report", "speed" in str(why) and d.stops == 1, str(why))
    d, r = recorder()
    real, n = d.command, [0]

    def dying(*a):
        n[0] += 1
        return None if n[0] > 600 else real(*a)
    d.command = dying
    _, why = r.run(MOTIONS["sin_sin"], "sin_sin", 15.0, 0.6)
    ck.check("silent drive: stops and cuts torque", "answering" in str(why) and d.stops == 1, str(why))
    d, r = recorder()
    bad = d.command
    d.command = lambda *a: (_ for _ in ()).throw(OSError("bus gone")) if d.t > 2 else bad(*a)
    ck.check("driver error: torque is cut before the error is reported",
             bool(raises(OSError, lambda: r.run(MOTIONS["sin_sin"], "sin_sin", 15.0, 0.6))) and d.stops == 1)
    d, r = recorder()
    d.x = 2.5
    ck.check("wrong zero: refuses to move", bool(raises(Abort, lambda: r.run(MOTIONS["sin_sin"], "sin_sin", 15.0, 0.6)))
             and d.stops == 0 and not d.queue)
    ck.check("every motion has a speed limit", set(MOTIONS) <= set(MAX_SPEED))

    # --- torque scale without a torque sensor ------------------------------------------------------
    for true in (0.85, 1.15, 1.4):
        d, r = recorder(zero=0.1, torque_scale=true)
        e, why = r.run(SlowSweep(), "slow_sweep", 40.0, 1.0)
        s = scale.analyze(dict(RIG, kp=40.0, kd=1.0, entries=e))
        ck.check(f"slow sweep finds torque scale {true}", why is None and abs(s["scale"] / true - 1) < 0.01,
                 f"{s['scale']:.4f}, zero off by {np.degrees(s['bottom']):.2f}°")

    # --- the search ----------------------------------------------------------------------------------
    def bowl(x, c=0.5 + 0.01 * np.arange(10)):
        return 100 * ((x - c) ** 2 * np.logspace(0, 3, 10)).sum(1)
    start = 0.5 + 0.01 * np.arange(10) + 0.002                      # a lucky guess, better than early generations
    _, f, hist, _, _ = run_cma(SimpleNamespace(objective_unit=bowl), start, sigma=0.2, popsize=20, seed=0, gens=600,
                               patience=20, tol=1e-6, log_every=0)
    first = next((h["gen"] for h in hist if h["gen_best"] < bowl(start[None])[0]), 0)
    ck.check("search keeps going when the starting guess is hard to beat", f < 1e-4 and first > 20,
             f"first beaten at generation {first}, ended at {f:.1e}")

    # --- choosing a model -------------------------------------------------------------------------
    plain = {"a": dict(driven=1.0, drops=4.0), "b": dict(driven=2.0, drops=None)}
    half = {"a": dict(driven=0.5, drops=4.0), "b": dict(driven=1.0, drops=None)}
    ck.check("score: driving and drops count equally, missing drops are skipped",
             abs(relative(half, plain) - 0.5 ** 0.5) < 1e-12 and relative(plain, plain) == 1.0)
    ck.check("score: drop weight 0 looks at driving only", abs(relative(half, plain, 0.0) - 0.5) < 1e-12)
    cfg = load_config("rs06")
    logs = load_logs(cfg)
    ck.check("RS06: every load and the new arm are left out in turn, never the arm with most recordings",
             len(conditions(logs)) == 9 and "length:0.2" in conditions(logs) and "length:0.1" not in conditions(logs))
    ck.check("RS06: 2 ms sub-steps", substeps_for(cfg, logs) == 2)

    # --- a fresh motor, its checks, and importing --------------------------------------------------
    tmp = tempfile.mkdtemp(prefix="actubench_toolkit_")
    try:
        os.makedirs(os.path.join(tmp, "configs"))
        path = os.path.join(tmp, "configs", "m1.json")
        raw = make_config("m1", 20.0, 0.03)
        dump_config(raw, path)
        with open(path) as f:
            ck.check("config survives being written", json.load(f) == raw)
        cfg = load_config(path)
        ck.check("data folder sits next to configs", cfg["data_dir"] == os.path.join(tmp, "data", "m1"))
        runs = []
        for i, m in enumerate((0.3, 1.0, 2.0)):
            for j, (name, motion) in enumerate(MOTIONS.items()):
                d = load_driver("simulated", {**RIG, "mass": m})
                e, _ = Recorder(d, 0.004, log=lambda *_: None).run(motion, name, 15.0 + 10 * (j % 2), 0.6)
                h = dict(RIG, mass=m, motor="m1", trajectory=name, kp=15.0 + 10 * (j % 2), kd=0.6)
                runs.append((h, e, f"2026-01-01_{i:02d}{j:02d}00"))

        def recheck(change):
            shutil.rmtree(cfg["data_dir"], ignore_errors=True)
            for h, e, stamp in runs:
                h, e = change(dict(h), [dict(x) for x in e])
                save(cfg["data_dir"], h, e, stamp)
            return check(cfg)[0]
        ck.check("good recordings pass", recheck(lambda h, e: (h, e)) == [])

        def negate(h, e):
            for x in e:
                x["position"] += np.pi
                x["goal_position"] += np.pi
            return h, e
        ck.check("zero at the top is caught", len(recheck(negate)) > 0)
        ck.check("motor-side gains are caught", any("output shaft" in x for x in recheck(
            lambda h, e: ({**h, "kp": h["kp"] / 81, "kd": h["kd"] / 81}, e))))
        ck.check("slow logging is caught", any("slower" in x for x in recheck(lambda h, e: (h, e[::4]))))

        h, e, stamp = runs[1]
        csv = os.path.join(tmp, "run.csv")
        with open(csv, "w") as f:
            f.write("t,pos_deg,cmd_deg\n")
            f.writelines(f"{x['timestamp']},{np.degrees(x['position'])},{np.degrees(x['goal_position'])}\n" for x in e)
        shutil.rmtree(cfg["data_dir"])
        importer.main([csv, "--motor", path, "--motion", h["trajectory"], "--kp", "25", "--kd", "0.6", "--mass", "1",
                       "--arm-mass", "0.02", "--length", "0.1", "--degrees", "--columns", "time=t", "angle=pos_deg",
                       "goal=cmd_deg", "--date", stamp])
        with open(os.path.join(cfg["data_dir"], os.listdir(cfg["data_dir"])[0])) as f:
            got = json.load(f)["entries"]
        ck.check("CSV in degrees imports unchanged",
                 max(abs(a["position"] - b["position"]) for a, b in zip(got, e)) < 1e-9 and len(got) == len(e))
        ck.check("a release without torque_on is refused", bool(raises(ValueError, lambda: importer.write_log(
            tmp, motor="m1", motion="lift_and_drop", t=range(20), angle=range(20), goal=range(20), kp=1, kd=1, mass=1,
            arm_mass=0, length=0.1))))
    finally:
        shutil.rmtree(tmp)
    ck.check("simulated motor's true values are complete", {"armature", "torque_scale", "Fc", "Fs", "b"} <= set(TRUE))
    ck.finish()


if __name__ == "__main__":
    main()
