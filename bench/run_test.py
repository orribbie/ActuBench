#!/usr/bin/env python3
"""Free-shaft characterization tests: run one test on one motor.

Usage (from bench/):
    python3 run_test.py --model rs06 --test t3 --unit SN001 --id 1
    python3 run_test.py --model el05 --test t0 --unit A --iface robstride_adapter \
        --channel /dev/ttyUSB0

Merges configs/models/<model>.yaml + configs/tests/<test>.yaml (+ the test's
per_model override block), builds the safety supervisor from the merged
limits, runs the test, and saves runs/<stamp>_<test>_<model>_<unit>/.
"""
import argparse
import os
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from charlab.bus import open_bus                      # noqa: E402
from charlab.logger import RunLog, make_run_dir       # noqa: E402
from charlab.motor import RobstrideMotor              # noqa: E402
from charlab.runner import TESTS, execute             # noqa: E402
from charlab.safety import Limits, Supervisor         # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def load_config(model: str, test: str) -> dict:
    with open(os.path.join(HERE, "configs", "models", f"{model}.yaml")) as f:
        mcfg = yaml.safe_load(f)
    with open(os.path.join(HERE, "configs", "tests", f"{test}.yaml")) as f:
        tcfg = yaml.safe_load(f)
    cfg = {**mcfg, **tcfg}
    override = (tcfg.get("per_model") or {}).get(model) or {}
    cfg.update(override)
    cfg["model"], cfg["test"] = model, test
    return cfg


def build_supervisor(cfg: dict) -> Supervisor:
    hard = cfg["hard_limits"]
    soft = cfg.get("safety", {})
    # Torque ceiling: normally the model's continuous-safe hard limit. A test
    # that legitimately produces short (<0.2 s) transients -- T5 step responses
    # saturate the servo by design -- may declare `transient_torque: true` and
    # then the (higher, still stall-table-safe) hard_limits.torque_transient_nm
    # applies instead. RS06 t5 aborted at 14.1 Nm against the 13 Nm continuous
    # ceiling on 2026-07-20; large-amplitude steps were never measured.
    tau_ceiling = float(hard["torque_nm"])
    if cfg.get("transient_torque", False):
        tau_ceiling = float(hard.get("torque_transient_nm", tau_ceiling))
    lim = Limits(
        pos_min=float(soft.get("pos_min", -6.0)),
        pos_max=float(soft.get("pos_max", 6.0)),
        vel_max=min(float(soft.get("vel_max", hard["velocity_rad_s"])),
                    float(hard["velocity_rad_s"])),
        tau_max=min(float(soft.get("tau_max", tau_ceiling)), tau_ceiling),
        temp_max=min(float(soft.get("temp_max", hard["motor_temp_c"])),
                     float(hard["motor_temp_c"])),
        temp_start_max=float(soft.get("temp_start_max", 40.0)),
        max_duration=float(soft.get("max_duration", 1800.0)),
        vbus_min=float(cfg["psu"]["vbus_min"]),
        vbus_max=float(cfg["psu"]["vbus_max"]),
    )
    return Supervisor(limits=lim, estop_mode=cfg.get("estop_mode", "coast"),
                      estop_kd=float(cfg.get("estop_kd", 1.0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["el05", "rs06", "rs03"])
    ap.add_argument("--test", required=True, choices=sorted(TESTS))
    ap.add_argument("--id", type=int, default=1, help="motor CAN id")
    ap.add_argument("--unit", required=True, help="unit serial/tag, e.g. SN001")
    ap.add_argument("--iface", default="socketcan",
                    choices=["socketcan", "robstride_adapter", "slcan", "gs_usb"])
    ap.add_argument("--channel", default="can0")
    ap.add_argument("--out", default=os.path.join(HERE, "runs"))
    ap.add_argument("--yes", action="store_true", help="skip confirmation prompt")
    args = ap.parse_args()

    cfg = load_config(args.model, args.test)
    cfg["unit"] = args.unit
    cfg["motor_id"] = args.id

    psu_i = cfg.get("psu_current_limit_a", {}).get(args.test, None)
    print("=" * 70)
    print(f" charlab {args.test.upper()}  model={args.model}  unit={args.unit}  "
          f"CAN id={args.id}")
    print(f" PSU: {cfg['psu']['voltage']} V, current limit {psu_i} A "
          f"(SET THIS ON THE SUPPLY NOW)")
    print(f" mechanical config: {cfg.get('mech_config', '?')} -- "
          f"{cfg.get('mech_note', '')}")
    print("=" * 70)
    if not args.yes:
        if input("Confirm rig + PSU set as above (yes/no): ").strip().lower() != "yes":
            print("aborted")
            return 1

    out_dir = make_run_dir(args.out, args.test, args.model, args.unit)
    log = RunLog(out_dir, meta={"config": cfg, "iface": args.iface,
                                "channel": args.channel, "psu": cfg["psu"],
                                "psu_current_limit_a": psu_i})
    bus = open_bus(args.iface, args.channel)
    try:
        motor = RobstrideMotor(bus, args.id, args.model)
        sup = build_supervisor(cfg)
        execute(motor, sup, log, cfg)
    finally:
        try:
            bus.shutdown()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
