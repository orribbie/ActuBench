"""Fixed-rate test loop + per-test orchestration for T0..T9.

Each test function takes (motor, sup, log, cfg) where cfg is the merged
model+test YAML (see run_test.py). All tests obey the same skeleton:
preflight -> configure mode/limits -> settle -> excite (fixed-rate loop with
supervisor checks every tick) -> cooldown -> stop.
"""
import time

import numpy as np

from . import signals
from .motor import MotorError
from .safety import preflight


# --------------------------------------------------------------------------
# generic fixed-rate loop
# --------------------------------------------------------------------------

def run_loop(motor, sup, log, cfg, duration, tick_fn, mode="op",
             poll_every=None, label=""):
    """tick_fn(t) -> command value (meaning depends on mode).
    mode: 'op'       -> tick_fn returns target position [rad] (gains from cfg)
          'op_tau'   -> tick_fn returns feed-forward torque [Nm], kp=kd=0
          'current'  -> tick_fn returns iq [A]
          'velocity' -> tick_fn returns speed [rad/s]
          'passive'  -> no command; rely on active reporting / drain
    Returns False if the supervisor tripped.
    """
    rate = float(cfg["rate_hz"])
    dt = 1.0 / rate
    kp = float(cfg.get("kp", 0.0))
    kd = float(cfg.get("kd", 0.0))
    poll_every = poll_every or int(cfg.get("poll_every", max(1, int(rate / 5))))
    n = int(round(duration * rate))
    log.event(f"loop start [{label}] mode={mode} rate={rate}Hz duration={duration:.1f}s "
              f"kp={kp} kd={kd}")
    t_next = time.monotonic()
    for i in range(n):
        t_next += dt
        t = i * dt
        cmd = float(tick_fn(t))
        fb, t_tx, t_rx = None, time.monotonic(), None
        try:
            if mode == "op":
                fb, t_tx, t_rx = motor.op_command(pos=cmd, vel=0.0, kp=kp, kd=kd,
                                                  tau_ff=0.0, timeout=dt * 0.8)
            elif mode == "op_tau":
                from charlab.models import MODELS
                kt = MODELS[cfg["model"]].kt_out
                fb = motor.current_command(cmd / kt)
                t_tx = t_rx = time.monotonic()
            elif mode == "current":
                fb = motor.current_command(cmd)
            elif mode == "velocity":
                fb = motor.velocity_command(cmd)
            elif mode == "passive":
                motor.drain()
                fb = motor.last_feedback
            else:
                raise ValueError(mode)
        except MotorError as e:
            log.event(f"comm error at t={t:.3f}: {e}")
        now = time.monotonic()
        miss = 1 if now > t_next + dt else 0
        log.tick(t_tx, t_rx, cmd, fb, cmd2=kp, miss=miss)

        reason = sup.check_feedback(fb) or sup.check_time()
        if not reason and (i % poll_every) == poll_every - 1:
            slow = motor.snapshot_slow()
            log.slow_poll(slow)
            reason = sup.check_slow(slow)
        if reason:
            sup.trip(motor, reason, log)
            return False

        sleep = t_next - time.monotonic()
        if sleep > 0:
            time.sleep(sleep)
    log.event(f"loop done [{label}]")
    return True


def _settle(motor, sup, log, cfg, seconds=1.0, hold_pos=None):
    """Gentle hold at current (or given) position before excitation."""
    if hold_pos is None:
        hold_pos = motor.read_param("mechPos")
    
    c = {**cfg, "rate_hz": 100}
    if "repos_kp" in cfg:
        c["kp"] = cfg["repos_kp"]
    if "repos_kd" in cfg:
        c["kd"] = cfg["repos_kd"]
        
    # scale settle time by distance so large repositions are gentle
    cur_pos = motor.last_feedback.pos if motor.last_feedback else hold_pos
    dist = abs(hold_pos - cur_pos)
    settle_s = max(seconds, min(dist * 0.5, 10.0))
    
    def f(t):
        if t >= settle_s:
            return hold_pos
        # smooth ramp from cur_pos to hold_pos
        return cur_pos + (hold_pos - cur_pos) * (t / settle_s)
        
    return run_loop(motor, sup, log, c, settle_s, f,
                    mode="op", label="settle"), hold_pos


def _setup_velocity_mode(motor, cfg, spec):
    motor.set_mode("velocity")
    motor.write_param("limit_cur", float(cfg["limit_cur_a"]))
    motor.write_param("acc_rad", float(cfg.get("acc_rad", 20.0)))
    motor.enable()


def _setup_current_mode(motor, cfg=None):
    motor.set_mode("current")
    if cfg is not None:
        motor.write_param("limit_cur", float(cfg.get("limit_cur_a", 6.0)))
    motor.enable()


def _setup_op_mode(motor):
    motor.set_mode("op")
    motor.enable()


# --------------------------------------------------------------------------
# T0 -- comms, scaling, latency, noise floors, register dump
# --------------------------------------------------------------------------

def t0_comms(motor, sup, log, cfg):
    # (a) register dump
    log.event("T0a: register dump")
    dump = motor.dump_registers(include_obs=True)
    log.save_json("register_dump.json", dump)
    obs_ok = sum(v is not None for k, v in dump.items() if k in
                 ("motorTemp", "faultSta", "torque_fdb"))
    log.event(f"T0a: obs-block readable: {obs_ok}/3 (motorTemp/faultSta/torque_fdb)")

    # (b) static noise floors -- enabled, zero gains, zero torque (energized, torque-free)
    log.event("T0b: static noise, enabled zero-gain")
    _setup_current_mode(motor)
    f, dur = signals.constant(0.0, float(cfg["noise_duration_s"]))
    if not run_loop(motor, sup, log, cfg, dur, f, mode="op_tau", label="T0b"):
        return
    motor.stop()

    # (c) RTT: parameter-read round trips
    log.event("T0c: RTT measurement")
    n = int(cfg["rtt_reads"])
    rtts = []
    for _ in range(n):
        t0 = time.monotonic()
        try:
            motor.read_param("mechPos")
            rtts.append(time.monotonic() - t0)
        except MotorError:
            rtts.append(float("nan"))
    r = np.asarray(rtts) * 1e3
    stats = {"rtt_ms_median": float(np.nanmedian(r)),
             "rtt_ms_p99": float(np.nanpercentile(r, 99)),
             "rtt_ms_max": float(np.nanmax(r)),
             "rtt_timeouts": int(np.sum(np.isnan(r)))}
    log.save_json("rtt.json", stats)
    log.event(f"T0c: {stats}")

    # (d) command->motion latency: gentle square wave at moderate gains
    log.event("T0d: command->motion latency square wave")
    _setup_op_mode(motor)
    ok, center = _settle(motor, sup, log, cfg, 1.0)
    if not ok:
        return
    f, dur = signals.square(float(cfg["latency_amp_rad"]),
                            float(cfg["latency_freq_hz"]),
                            int(cfg["latency_cycles"]), offset=center)
    if not run_loop(motor, sup, log, cfg, dur, f, mode="op", label="T0d"):
        return
    motor.stop()

    # (e) scaling check: +step_rad step, compare against float32 mechPos
    log.event("T0e: scaling check (load-side vs rotor-side)")
    _setup_op_mode(motor)
    p0 = motor.read_param("mechPos")
    step = float(cfg["scale_step_rad"])
    f, dur = signals.constant(p0 + step, 3.0)
    if not run_loop(motor, sup, log, cfg, dur, f, mode="op", label="T0e"):
        return
    p1 = motor.read_param("mechPos")
    motor.stop()
    log.save_json("scaling.json", {
        "commanded_step_rad": step, "measured_step_rad": p1 - p0,
        "verdict_load_side": bool(abs((p1 - p0) - step) < 0.1 * abs(step))})
    log.event(f"T0e: commanded {step:+.3f} rad, mechPos moved {p1 - p0:+.3f} rad")


# --------------------------------------------------------------------------
# T1 -- static torque calibration (current staircase against lever/load cell)
# --------------------------------------------------------------------------

def t1_kt(motor, sup, log, cfg):
    _setup_current_mode(motor)
    lv = [float(x) for x in cfg["iq_levels_a"]]
    f, dur = signals.staircase(lv, float(cfg["dwell_s"]),
                               bipolar=bool(cfg.get("bipolar", True)))
    run_loop(motor, sup, log, cfg, dur, f, mode="current", label="T1")
    motor.stop()
    log.event("T1: enter lever/load-cell readings per level into "
              "external_load.csv (see README) before analysis")


# --------------------------------------------------------------------------
# T2 -- breakaway / stiction (slow current ramp until motion)
# --------------------------------------------------------------------------

def t2_breakaway(motor, sup, log, cfg):
    poses = [float(x) for x in cfg["poses_rad"]]
    rate_nm_s = float(cfg["ramp_nm_per_s"])
    kt = motor.spec.kt_out
    ramp_a_s = rate_nm_s / kt
    cap_a = float(cfg["ramp_cap_a"])
    # Motion detector: POSITION displacement (immune to velocity-estimate noise
    # -- RS06 idles at sigma_v ~0.06 rad/s, which false-triggered the old
    # velocity-threshold detector and read breakaway BELOW Coulomb friction).
    pos_thresh = float(cfg.get("pos_thresh_rad", 0.02))
    results = []
    for pose in poses:
        for sign in (1, -1):
            # reposition in op mode
            _setup_op_mode(motor)
            f, dur = signals.constant(pose, 2.0)
            if not run_loop(motor, sup, log, {**cfg, "kp": cfg["repos_kp"],
                            "kd": cfg["repos_kd"]}, dur, f, mode="op",
                            label=f"T2 repos {pose:+.2f}"):
                return
            motor.stop()
            time.sleep(0.5)
            # slow ramp in current mode until motion
            _setup_current_mode(motor)
            log.event(f"T2 ramp: pose={pose:+.2f} dir={sign:+d}")
            t_start = time.monotonic()
            broke = None
            dt = 1.0 / float(cfg["rate_hz"])
            p0 = None
            while True:
                t = time.monotonic() - t_start
                iq = sign * min(ramp_a_s * t, cap_a)
                fb = motor.current_command(iq)
                log.tick(time.monotonic(), None, iq, fb)
                reason = sup.check_feedback(fb)
                if reason:
                    sup.trip(motor, reason, log)
                    return
                if fb is not None:
                    if p0 is None:
                        p0 = fb.pos
                    elif abs(fb.pos - p0) > pos_thresh:
                        broke = iq
                        break
                if abs(iq) >= cap_a and t > cap_a / ramp_a_s + 2.0:
                    log.event("T2: cap reached without motion")
                    break
                time.sleep(dt)
            motor.current_command(0.0)
            motor.stop()
            if broke is not None:
                results.append({"pose": pose, "dir": sign, "iq_break_a": broke,
                                "tau_break_nm_ktnom": broke * kt})
                log.event(f"T2: breakaway iq={broke:.3f} A "
                          f"(~{broke * kt:.3f} Nm @ nominal Kt)")
            time.sleep(0.5)
    log.save_json("breakaway.json", results)


# --------------------------------------------------------------------------
# T3 -- constant-velocity friction sweep
# --------------------------------------------------------------------------

def t3_friction(motor, sup, log, cfg):
    vmax = motor.spec.no_load_speed
    speeds = []
    for fr in cfg["speeds_frac_vmax"]:
        speeds += [fr * vmax, -fr * vmax]
    _setup_velocity_mode(motor, cfg, motor.spec)
    f, dur = signals.dwell_ladder(speeds, float(cfg["dwell_s"]),
                                  randomize=bool(cfg.get("randomize_order", True)),
                                  seed=int(cfg.get("seed", 0)))
    run_loop(motor, sup, log, cfg, dur, f, mode="velocity", label="T3")
    motor.velocity_command(0.0)
    motor.stop()


# --------------------------------------------------------------------------
# T4 -- backdrive (motor disabled, human/partner drives; we just log)
# --------------------------------------------------------------------------

def t4_backdrive(motor, sup, log, cfg):
    damper = cfg.get("damper", None)
    if damper is not None:
        motor.write_param("damper", int(damper))
        log.event(f"T4: damper={damper}")
    motor.stop()
    motor.set_active_report(True, interval_ms=int(cfg.get("report_ms", 10)))
    log.event("T4: motor DISABLED, active reporting on -- backdrive the output "
              "now (slow/medium/fast, both directions). Ctrl-C when done.")
    f, dur = signals.constant(0.0, float(cfg["duration_s"]))
    try:
        run_loop(motor, sup, log, cfg, dur, f, mode="passive", label="T4")
    finally:
        motor.set_active_report(False)


# --------------------------------------------------------------------------
# T5 -- step responses
# --------------------------------------------------------------------------

def t5_steps(motor, sup, log, cfg):
    _setup_op_mode(motor)
    ok, center = _settle(motor, sup, log, cfg, 1.0,
                         hold_pos=float(cfg.get("center_rad", 0.0)))
    if not ok:
        return
    for gain_scale in cfg.get("gain_scales", [1.0]):
        c = {**cfg, "kp": cfg["kp"] * gain_scale, "kd": cfg["kd"] * gain_scale}
        f, dur = signals.step_train([float(a) for a in cfg["amplitudes_rad"]],
                                    float(cfg["dwell_s"]), int(cfg["repeats"]),
                                    center=center)
        log.event(f"T5: gain_scale={gain_scale} kp={c['kp']} kd={c['kd']}")
        if not run_loop(motor, sup, log, c, dur, f, mode="op",
                        label=f"T5 g{gain_scale}"):
            return
    motor.stop()


# --------------------------------------------------------------------------
# T6 -- position FRF (log chirp + multisine)
# --------------------------------------------------------------------------

def t6_frf(motor, sup, log, cfg):
    _setup_op_mode(motor)
    ok, center = _settle(motor, sup, log, cfg, 1.0,
                         hold_pos=float(cfg.get("center_rad", 0.0)))
    if not ok:
        return
    for rep in range(int(cfg["repeats"])):
        f, dur = signals.log_chirp(float(cfg["amp_rad"]), float(cfg["f0_hz"]),
                                   float(cfg["f1_hz"]),
                                   float(cfg["chirp_duration_s"]), offset=center)
        if not run_loop(motor, sup, log, cfg, dur, f, mode="op",
                        label=f"T6 chirp rep{rep}"):
            return
        f, dur = signals.multisine(float(cfg["amp_rad"]),
                                   [float(x) for x in cfg["multisine_hz"]],
                                   float(cfg["multisine_duration_s"]),
                                   seed=rep + 1, offset=center)
        if not run_loop(motor, sup, log, cfg, dur, f, mode="op",
                        label=f"T6 msine rep{rep}"):
            return
    motor.stop()


# --------------------------------------------------------------------------
# T7 -- velocity tracking
# --------------------------------------------------------------------------

def t7_velocity(motor, sup, log, cfg):
    vmax = motor.spec.no_load_speed
    for acc in cfg["acc_rad_list"]:
        c = {**cfg, "acc_rad": acc}
        _setup_velocity_mode(motor, c, motor.spec)
        log.event(f"T7: acc_rad={acc}")
        steps = [float(fr) * vmax for fr in cfg["step_frac_vmax"]]
        f, dur = signals.staircase(steps, float(cfg["dwell_s"]), bipolar=True)
        if not run_loop(motor, sup, log, c, dur, f, mode="velocity",
                        label=f"T7 steps acc{acc}"):
            return
        for freq in cfg["sine_hz"]:
            f, dur = signals.sine(float(cfg["sine_amp_frac_vmax"]) * vmax,
                                  float(freq), int(cfg["sine_cycles"]))
            if not run_loop(motor, sup, log, c, dur, f, mode="velocity",
                            label=f"T7 sine {freq}Hz"):
                return
        motor.velocity_command(0.0)
        motor.stop()


# --------------------------------------------------------------------------
# T8 -- current/torque loop (LOCKED ROTOR -- short bursts, tight temp guard)
# --------------------------------------------------------------------------

def t8_current_loop(motor, sup, log, cfg):
    locked = bool(cfg.get("locked_rotor", True))
    if locked:
        log.event("T8: CONFIRM the output is clamped/locked before continuing.")
        _setup_current_mode(motor)
        # step bursts
        for lvl in cfg["iq_step_levels_a"]:
            f, dur = signals.piecewise([(0.0, 0.5), (float(lvl), float(cfg["step_hold_s"])),
                                        (0.0, float(cfg["cool_gap_s"]))])
            if not run_loop(motor, sup, log, cfg, dur, f, mode="current",
                            label=f"T8 step {lvl}A"):
                return
        # chirp burst
        f, dur = signals.log_chirp(float(cfg["chirp_amp_a"]), float(cfg["chirp_f0_hz"]),
                                   float(cfg["chirp_f1_hz"]), float(cfg["chirp_duration_s"]))
        run_loop(motor, sup, log, cfg, dur, f, mode="current", label="T8 chirp")
        motor.current_command(0.0)
        motor.stop()
    else:
        log.event("T8: locked_rotor=false -- cogging-only pass (free shaft)")
    # cogging pass (config A -- UNLOCK first; runner pauses for operator)
    if cfg.get("cogging_pass", False):
        if locked:
            input("T8 cogging: UNLOCK the output (free shaft), then press Enter...")
        c = {**cfg, "limit_cur_a": cfg["cogging_limit_cur_a"]}
        _setup_velocity_mode(motor, c, motor.spec)
        f, dur = signals.constant(float(cfg["cogging_speed_rad_s"]),
                                  float(cfg["cogging_duration_s"]))
        run_loop(motor, sup, log, c, dur, f, mode="velocity", label="T8 cogging")
        motor.velocity_command(0.0)
        motor.stop()


# --------------------------------------------------------------------------
# T9 -- inertia: (a) torque pulses from rest, (b) free decay / pendulum
# --------------------------------------------------------------------------

def t9_inertia(motor, sup, log, cfg):
    variant = cfg.get("variant", "pulses")
    if variant == "pulses":
        _setup_current_mode(motor, cfg)   # Use current mode to bypass RobStride op_tau bugs
        tau = float(cfg["pulse_tau_nm"])
        f, dur = signals.pulses(tau, float(cfg["pulse_width_s"]),
                                float(cfg["pulse_gap_s"]), int(cfg["pulse_count"]),
                                alternate=True)
        run_loop(motor, sup, log, cfg, dur, f, mode="op_tau", label="T9a pulses")
        motor.stop()
    elif variant == "decay":
        motor.stop()
        motor.set_active_report(True, interval_ms=int(cfg.get("report_ms", 10)))
        log.event("T9b: raise the lever to the release angle, press Enter, "
                  "then RELEASE it cleanly.")
        input("ready? ")
        f, dur = signals.constant(0.0, float(cfg["duration_s"]))
        try:
            run_loop(motor, sup, log, cfg, dur, f, mode="passive", label="T9b decay")
        finally:
            motor.set_active_report(False)
    else:
        raise ValueError(variant)


# --------------------------------------------------------------------------
# T14 -- broadband ID: PRBS + multisine on the position reference (op mode).
# The dataset for the grey-box servo fit and the sim replay validation (V1).
# --------------------------------------------------------------------------

def t14_prbs(motor, sup, log, cfg):
    _setup_op_mode(motor)
    ok, center = _settle(motor, sup, log, cfg, 1.0,
                         hold_pos=float(cfg.get("center_rad", 0.0)))
    if not ok:
        return
    for clock in cfg["prbs_clock_hz_list"]:
        f, dur = signals.prbs(float(cfg["amp_rad"]), float(clock),
                              float(cfg["prbs_duration_s"]),
                              seed=int(cfg.get("seed", 2)) + int(clock),
                              offset=center)
        if not run_loop(motor, sup, log, cfg, dur, f, mode="op",
                        label=f"T14 prbs{int(clock)}"):
            return
        # brief re-center between segments
        ok, _ = _settle(motor, sup, log, cfg, 1.0, hold_pos=center)
        if not ok:
            return
    f, dur = signals.multisine(float(cfg["amp_rad"]),
                               [float(x) for x in cfg["multisine_hz"]],
                               float(cfg["multisine_duration_s"]),
                               seed=int(cfg.get("seed", 2)) + 99, offset=center)
    run_loop(motor, sup, log, cfg, dur, f, mode="op", label="T14 msine")
    motor.stop()


# --------------------------------------------------------------------------
# T1S -- torque-COMMAND-SCALE check (free shaft, internal sensors only).
#
# Resolves the J_servo vs J_T9 ambiguity (actuator_characteristics.md 13.4)
# WITHOUT a lever rig, by exploiting the fact that `iqf` is a float32 register
# in AMPS -- it is NOT subject to the 16-bit command scaling that t_ff is.
#
#   phase A (control): current mode, iq_ref (float32) staircase -> read iqf.
#                      iqf must track iq_ref ~1:1, else the iqf path itself is
#                      untrustworthy and phase B means nothing.
#   phase B (probe):   op mode, kp=kd=0, t_ff (u16 over +/-t_max) staircase ->
#                      read iqf. R = iqf*Kt_nom / tau_cmd.
#                      R ~ 1.0  => the commanded torque arrived intact
#                                  => t_max is right => the J gap must be a kp
#                                     scale effect (hypothesis B)
#                      R ~ 0.6  => the firmware received only 0.6x our torque
#                                  => t_max is WRONG => J_T9 was overestimated
#                                     by the same factor (hypothesis A), and
#                                     J_true = J_servo.
#
# In op-mode with kp=kd=0 the commanded torque maps straight to iq, so the
# result does NOT depend on shaft motion or friction -- short pulses suffice.
# --------------------------------------------------------------------------

def t1s_torque_scale(motor, sup, log, cfg):
    spec = motor.spec
    dt = 1.0 / float(cfg["rate_hz"])
    pulse_s = float(cfg["pulse_s"])
    gap_s = float(cfg.get("gap_s", 1.5))
    rows = []

    def _burst(mode, cmd_value, label):
        """Apply cmd for pulse_s while polling float32 iqf; return samples.

        Returns the raw sample list -- the caller takes a TAIL median, never a
        whole-window median: the first RS03 run (2026-07-21) averaged over the
        current's rise and produced an affine iqf = 0.285*cmd + 0.163 instead of
        a proportional response, which is uninterpretable.
        """
        iqs, t_end = [], time.monotonic() + pulse_s
        while time.monotonic() < t_end:
            if mode == "current":
                fb = motor.current_command(cmd_value)
            else:
                fb, _, _ = motor.op_command(pos=0.0, vel=0.0, kp=0.0, kd=0.0,
                                            tau_ff=cmd_value, timeout=dt * 0.8)
            try:
                iq = motor.read_param("iqf")
            except MotorError:
                iq = float("nan")
            iqs.append(iq)
            log.tick(time.monotonic(), None, cmd_value, fb, cmd2=iq)
            reason = sup.check_feedback(fb)
            if reason:
                sup.trip(motor, reason, log)
                return None
            time.sleep(dt)
        # release
        if mode == "current":
            motor.current_command(0.0)
        else:
            motor.op_command(pos=0.0, vel=0.0, kp=0.0, kd=0.0, tau_ff=0.0)
        vbus = float("nan")
        try:
            vbus = motor.read_param("VBUS")     # did the supply sag / fold back?
        except MotorError:
            pass
        motor.stop()
        log.slow_poll({"VBUS": vbus})
        time.sleep(gap_s)
        return iqs, vbus


def _burst_stats(iqs, tail_frac=0.4):
    """head/tail medians so a non-settled current is visible, not averaged away."""
    good = [v for v in iqs if v == v]
    if not good:
        return None
    n = len(good)
    n_tail = max(1, int(n * tail_frac))
    head = float(np.median(good[:max(1, n // 4)]))
    tail = float(np.median(good[-n_tail:]))
    return {"head": head, "tail": tail, "max": float(np.max(np.abs(good))),
            "n": n, "settled": bool(abs(tail - head) <= 0.2 * max(abs(tail), 1e-9))}

    # ---- phase A: current mode control ------------------------------------
    log.event("T1S phase A: current-mode iq_ref -> iqf (control)")
    _setup_current_mode(motor)
    for frac in cfg["iq_frac_levels"]:
        for sign in (1, -1):
            iq_cmd = sign * float(frac) * spec.i_rated_apk
            motor.set_mode("current")
            motor.enable()
            res = _burst("current", iq_cmd, f"A iq={iq_cmd:.2f}")
            if res is None:
                return
            iqs, vbus = res
            st = _burst_stats(iqs, float(cfg.get("tail_frac", 0.4)))
            if st:
                rows.append({"phase": "A_current", "cmd_a": iq_cmd,
                             "iqf_tail_a": st["tail"], "iqf_head_a": st["head"],
                             "iqf_max_a": st["max"], "settled": st["settled"],
                             "n": st["n"], "vbus_end": vbus,
                             "ratio": st["tail"] / iq_cmd if iq_cmd else None})
                log.event(f"T1S A: iq_ref={iq_cmd:+.2f} A -> iqf tail={st['tail']:+.2f} "
                          f"head={st['head']:+.2f} max={st['max']:.2f} "
                          f"(ratio {st['tail'] / iq_cmd:.3f}, "
                          f"{'settled' if st['settled'] else 'NOT SETTLED'}, "
                          f"VBUS {vbus:.1f})")

    # ---- phase B: op-mode t_ff probe --------------------------------------
    log.event("T1S phase B: op-mode t_ff -> iqf (the scale probe)")
    for frac in cfg["tau_frac_levels"]:
        for sign in (1, -1):
            tau_cmd = sign * float(frac) * spec.scaling.t_max
            motor.set_mode("op")
            motor.enable()
            res = _burst("op", tau_cmd, f"B tau={tau_cmd:.2f}")
            if res is None:
                return
            iqs, vbus = res
            st = _burst_stats(iqs, float(cfg.get("tail_frac", 0.4)))
            if st:
                tau_implied = st["tail"] * spec.kt_out
                rows.append({"phase": "B_opmode", "tau_cmd_nm": tau_cmd,
                             "iqf_tail_a": st["tail"], "iqf_head_a": st["head"],
                             "iqf_max_a": st["max"], "settled": st["settled"],
                             "n": st["n"], "vbus_end": vbus,
                             "tau_implied_nm": tau_implied,
                             "R": tau_implied / tau_cmd if tau_cmd else None})
                log.event(f"T1S B: t_ff={tau_cmd:+.2f} Nm -> iqf tail={st['tail']:+.2f} "
                          f"head={st['head']:+.2f} => tau_implied={tau_implied:+.2f} Nm "
                          f"(R={tau_implied / tau_cmd:.3f}, "
                          f"{'settled' if st['settled'] else 'NOT SETTLED'}, "
                          f"VBUS {vbus:.1f})")
    log.save_json("scale_probe.json", rows)
    motor.stop()


# --------------------------------------------------------------------------
# T9C -- inertia by impulse-momentum in CURRENT mode.
#
# The decisive experiment for the 13.4 ambiguity, and it needs neither a lever
# nor `iqf` (which turned out to be filtered with tau ~0.5 s, far longer than
# any safe free-shaft pulse -- that is why T1S phase A reads ~0.35).
#
# It uses ONLY quantities whose scale is already trusted:
#   * iq_ref  -- float32 AMPS, no 16-bit scaling
#   * velocity feedback -- scale validated by T7 (gain 1.00 at 0.2 Hz)
#   * Kt nominal (datasheet)
# J_cur = iq*Kt_nom/alpha  is then the true inertia if the datasheet Kt holds:
#   J_cur ~ J_servo   => op-mode t_ff is attenuated (t_max wrong), kp fine
#   J_cur ~ J_T9      => op-mode torque fine => the kp scale is off instead
#   J_cur ~ J_T9/0.35 => the CURRENT LOOP itself under-delivers, which would
#                        also mean every T2/T3 torque is overstated -- a third,
#                        separately-diagnosable outcome.
# --------------------------------------------------------------------------

def t9c_inertia_current(motor, sup, log, cfg):
    kt = motor.spec.kt_out
    iq = float(cfg["pulse_iq_a"])
    tau_equiv = iq * kt
    log.event(f"T9C: current-mode pulses iq={iq:.3f} A "
              f"(= {tau_equiv:.3f} Nm at nominal Kt {kt})")
    _setup_current_mode(motor)
    # log cmd in TORQUE-equivalent units so the T9 impulse analyzer applies
    # unchanged; cmd2 carries the raw amps for traceability.
    f_iq, dur = signals.pulses(iq, float(cfg["pulse_width_s"]),
                               float(cfg["pulse_gap_s"]),
                               int(cfg["pulse_count"]), alternate=True)
    rate = float(cfg["rate_hz"])
    dt = 1.0 / rate
    n = int(round(dur * rate))
    t_next = time.monotonic()
    for i in range(n):
        t_next += dt
        t = i * dt
        iq_cmd = float(f_iq(t))
        fb = motor.current_command(iq_cmd)
        log.tick(time.monotonic(), None, iq_cmd * kt, fb, cmd2=iq_cmd)
        reason = sup.check_feedback(fb) or sup.check_time()
        if reason:
            sup.trip(motor, reason, log)
            return
        sleep = t_next - time.monotonic()
        if sleep > 0:
            time.sleep(sleep)
    motor.current_command(0.0)
    motor.stop()


TESTS = {
    "t0": t0_comms, "t1": t1_kt, "t1s": t1s_torque_scale, "t2": t2_breakaway,
    "t3": t3_friction, "t4": t4_backdrive, "t5": t5_steps, "t6": t6_frf,
    "t7": t7_velocity, "t8": t8_current_loop, "t9": t9_inertia,
    "t9c": t9c_inertia_current, "t14": t14_prbs,
}


def execute(motor, sup, log, cfg):
    test = cfg["test"]
    expect_vbus = cfg.get("psu", {}).get("voltage", 48.0)
    try:
        # inside try so a preflight failure still saves meta.yaml with the reason
        preflight(motor, sup, expect_vbus, log)
        log.event(f"=== {test.upper()} on {cfg['model']} unit {cfg['unit']} ===")
        TESTS[test](motor, sup, log, cfg)
    except KeyboardInterrupt:
        sup.trip(motor, "operator Ctrl-C", log)
    except Exception as e:
        sup.trip(motor, f"exception: {e!r}", log)
        raise
    finally:
        try:
            motor.stop()
        except Exception:
            pass
        log.save(extra_meta={"tripped": sup.tripped, "trip_reason": sup.trip_reason})
