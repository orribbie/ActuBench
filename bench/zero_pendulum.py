# Find the pendulum's true hanging position and set the motor zero there.
#
# Method: the motor sweeps the arm
# slowly back and forth through the bottom while we record the holding torque.
#   tau(theta) = M*sin(theta - b)  + c*sign(dtheta/dt)   (gravity + Coulomb friction)
# Averaging the up- and down-sweeps cancels the friction term; a least-squares fit
# of A*sin(theta) + B*cos(theta) gives the bottom b = -atan2(B, A) exactly, without
# needing any free swing. Bonus outputs: M = m*g*L (mass check) and c (Coulomb).
#
# Needs a weight on the arm so gravity dominates friction (>= ~0.15 kg on the EL05).
# The sweep spans +/- `--span` rad around the CURRENT reading, so mount the arm
# roughly hanging (within ~40 deg of the bottom) before running.
#
#   cd bench && python zero_pendulum.py --model el05 --id 127 \
#        --iface robstride_adapter --channel /dev/ttyUSB0 --mass 0.175 --length 0.075
import argparse, sys, time
import numpy as np
from charlab.bus import open_bus
from charlab.motor import RobstrideMotor

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--id", type=int, default=1)
ap.add_argument("--iface", default="socketcan"); ap.add_argument("--channel", default="can0")
ap.add_argument("--span", type=float, default=1.2, help="sweep half-range around current reading [rad]")
ap.add_argument("--speed", type=float, default=0.3, help="sweep speed [rad/s]")
ap.add_argument("--cycles", type=int, default=2)
ap.add_argument("--kp", type=float, default=20.0)
# kd for the SWEEP, not for deployment. Must be sized to the motor's inertia, never inherited
# from a deploy gain: at the RS03's kd=14.9 the damping term is 14.9*0.3 = 4.5 N.m against a
# 0.47 N.m gravity signal, the arm lags ~15 deg behind the 0.3 rad/s ramp, and the sweep stops
# being quasi-static -- torque bias blew out to -0.194 N.m and the bottom estimate moved 30 deg
# (2026-09-08). Default targets zeta = 0.7 against the armature: EL05 0.58, RS06 1.05, RS03 2.18.
ap.add_argument("--kd", type=float, default=None)
ap.add_argument("--mass", type=float, default=None, help="tip mass [kg], for the m*g*L check")
ap.add_argument("--length", type=float, default=None, help="arm length axis->tip hole [m]")
ap.add_argument("--arm-mass", type=float, default=0.0, help="arm mass [kg]; used to back out the weight's effective radius")
ap.add_argument("--hold-kp", type=float, default=None, help="gain for the final hold before set_zero; default 15*kp capped at 0.4*kp_max. Residual = friction/hold_kp.")
ap.add_argument("--no-set", action="store_true", help="only measure, do not set zero")
a = ap.parse_args()

# charlab t9 armatures (results/*.yaml). Only used to size the sweep's own damping.
_ARMATURE = {"el05": 0.0086, "rs06": 0.0282, "rs03": 0.1207}
if a.kd is None:
    a.kd = round(2 * 0.7 * (a.kp * _ARMATURE.get(a.model, 0.01)) ** 0.5, 2)
    print(f"sweep kd not given -> using {a.kd} (zeta 0.7 vs the {a.model} armature at kp={a.kp:g})")

bus = open_bus(a.iface, a.channel); m = RobstrideMotor(bus, a.id, a.model, timeout=0.2)
m.enable()
def cmd(pos, kp=a.kp, kd=a.kd):
    fb, _, _ = m.op_command(pos=pos, vel=0.0, kp=kp, kd=kd, tau_ff=0.0); return fb
def move(q0, q1, speed, log=None):
    dur = abs(q1 - q0) / speed; t0 = time.monotonic()
    while (el := time.monotonic() - t0) < dur:
        fb = cmd(q0 + (q1 - q0) * el / dur)
        if fb and log is not None: log.append((fb.pos, fb.tau, np.sign(q1 - q0)))
        time.sleep(0.004)
try:
    q0 = m.read_param("mechPos"); print(f"start: mechPos {q0:+.3f} rad")
    lo, hi = q0 - a.span, q0 + a.span
    move(q0, lo, a.speed)                         # go to the low end (not logged)
    log = []
    for _ in range(a.cycles):
        move(lo, hi, a.speed, log); move(hi, lo, a.speed, log)
    move(lo, q0, a.speed)
    th = np.array([r[0] for r in log]); tau = np.array([r[1] for r in log]); sg = np.array([r[2] for r in log])
    # least squares: tau = A sin(th) + B cos(th) + c*sg
    # intercept column: a constant torque bias (sensor offset, asymmetric friction) must not
    # leak into the cos term, which would bias the bottom estimate
    X = np.column_stack([np.sin(th), np.cos(th), sg, np.ones_like(th)])
    (A, B, c, c0), *_ = np.linalg.lstsq(X, tau, rcond=None)
    raw_resid = (tau - X @ np.array([A, B, c, c0])).std()
    import json as _json; _json.dump({'theta': th.tolist(), 'tau': tau.tolist(), 'dir': sg.tolist()}, open('zero_sweep_last.json', 'w'))

    # DIRECTION-BALANCED estimate, used in preference to the raw fit above.
    # The raw least squares assumes the sign(v) column is orthogonal to sin/cos, which holds
    # only if up- and down-sweep samples are evenly spread over theta. Stick-slip on a
    # high-friction motor breaks that badly -- up to 94 % imbalance in a single bin on the
    # RS03 (2026-09-07) -- which couples the gravity amplitude to the friction term: K and
    # Coulomb correlated at 0.995 across four repeats at one load. Binning by angle and
    # averaging the two directions cancels friction EXACTLY within each bin, so gravity is
    # then fit on friction-free means. On that RS03 sweep it cut the residual 0.3455 ->
    # 0.0747 N.m and moved K from 0.9241 to 0.8646.
    NB = 25
    bins = np.linspace(th.min(), th.max(), NB + 1)
    ib = np.digitize(th, bins) - 1
    ctr, grav, fric = [], [], []
    for i in range(NB):
        up, dn = (ib == i) & (sg > 0), (ib == i) & (sg < 0)
        if up.sum() < 5 or dn.sum() < 5:
            continue
        ctr.append((bins[i] + bins[i + 1]) / 2)
        grav.append((tau[up].mean() + tau[dn].mean()) / 2)   # friction cancels
        fric.append((tau[up].mean() - tau[dn].mean()) / 2)   # gravity cancels
    ctr, grav, fric = np.array(ctr), np.array(grav), np.array(fric)
    if len(ctr) < 8:
        print(f"WARNING: only {len(ctr)} direction-balanced bins; keeping the raw fit")
        resid = tau - X @ np.array([A, B, c, c0])
    else:
        Xb = np.column_stack([np.sin(ctr), np.cos(ctr), np.ones_like(ctr)])
        (A, B, c0), *_ = np.linalg.lstsq(Xb, grav, rcond=None)
        c = float(fric.mean())
        resid = grav - Xb @ np.array([A, B, c0])
        print(f"balanced: {len(ctr)} bins, residual rms {resid.std():.4f} N.m"
              f"  (raw least-squares residual was {raw_resid:.4f})")
    M = float(np.hypot(A, B)); b = float(-np.arctan2(B, A))
    b = b + 2 * np.pi * np.round((q0 - b) / (2 * np.pi))   # phase is modulo 2*pi: bring it next to the start angle
    # tau = M sin(th - b)  -> sign convention: gravity torque must be *restoring*; if the fitted
    # M sin(th-b) has the wrong sign the bottom is b+pi (the arm was near the TOP). Pick the
    # solution where the local slope d tau/d th at the bottom is negative (restoring).
    slope = M * np.cos(0.0)  # slope of M sin(x) at x=0 is +M; restoring means tau decreases with th
    # `resid` is already set above -- balanced residual when the binning succeeded, raw otherwise.
    # Do NOT recompute it from X here: after the balanced fit, A/B/c0 no longer correspond to X's
    # four columns, so that would report a meaningless (and much larger) number.
    print(f"fit: |m g L| = {M:.4f} N.m, Coulomb c = {abs(c):.4f} N.m, torque bias {c0:+.4f} N.m, residual rms {resid.std():.4f} N.m, n={len(th)}")
    if a.mass and a.length:
        arm_term = a.arm_mass * 9.81 * a.length / 2          # uniform-rod approximation
        L_eff = (M - arm_term) / (a.mass * 9.81)
        print(f"     expected m g L = {a.mass*9.81*a.length:.4f} N.m at the tip hole; measured total {M:.4f} incl. arm term {arm_term:.4f}")
        print(f"     -> weight's effective radius (use as --length in record/all_record): {L_eff*1000:.1f} mm")
    # decide bottom vs top: at the true bottom, tau_fb (motor torque holding the arm) opposes gravity:
    # motor torque = +M sin(th-b) means the motor pushes up when th>b -> bottom. If A<0 in that frame
    # the fitted phase already accounts for it, so test the sign of d(tau)/d(th) at th=b.
    dtau = M * np.cos(0.0) if True else 0.0
    b_alt = b + np.pi if b + np.pi <= hi + 0.2 else b - np.pi
    # local slope around each candidate using the data itself
    def local_slope(center):
        sel = np.abs(((th - center + np.pi) % (2*np.pi)) - np.pi) < 0.35
        return np.polyfit(th[sel], tau[sel], 1)[0] if sel.sum() > 20 else np.nan
    s_b, s_alt = local_slope(b), local_slope(b_alt)
    print(f"candidates: b={b:+.4f} (slope {s_b:+.3f} N.m/rad)  b+pi={b_alt:+.4f} (slope {s_alt:+.3f})")
    bottom = b if (np.isnan(s_alt) or (not np.isnan(s_b) and s_b > 0)) else b_alt
    # sanity: bottom must be inside the swept range
    if not (lo - 0.2 <= bottom <= hi + 0.2):
        print("bottom estimate outside the swept range -> arm was mounted far from hanging. Re-mount roughly hanging and rerun. Nothing changed.")
        sys.exit(1)
    print(f"bottom = {bottom:+.4f} rad  (= {np.degrees(bottom - q0):+.1f} deg from where it started)")
    if a.no_set: sys.exit(0)
    move(q0, bottom, a.speed)
    # set_zero() stores wherever the motor ACTUALLY IS, so the arm must be AT the bottom, not
    # merely commanded there. Under position control the steady-state error is friction/kp:
    # 0.044/20 = 0.13 deg on the EL05 (invisible) but 0.813/20 = 2.3 deg on the RS03, which went
    # straight into the stored zero on 2026-09-07.
    # Iterating the setpoint by the residual does NOT work here: the arm is stuck, so the
    # correction builds torque until stiction breaks and it slips past (-1.80, -1.68, -1.45,
    # +0.75 deg on the RS03, 2026-09-07). The error is friction/kp, so RAISE kp instead --
    # ramped, because a step to high gain would jerk a loaded arm. At equilibrium the torque
    # is just what beats friction (~0.8 N.m), independent of kp, so the hold stays gentle.
    from charlab.models import MODELS
    hold_kp = a.hold_kp if a.hold_kp else min(a.kp * 15, 0.4 * MODELS[a.model].scaling.kp_max)
    held = None
    for i in range(1, 51):
        k = a.kp + (hold_kp - a.kp) * i / 50.0
        for _ in range(6):
            cmd(bottom, kp=k)
            time.sleep(0.004)
        if i % 10 == 0:
            held = m.read_param("mechPos")
            print(f"  hold: kp {k:6.1f} -> at {held:+.4f}, bottom {bottom:+.4f}, "
                  f"residual {np.degrees(bottom - held):+.2f} deg")
    held = m.read_param("mechPos")
    m.set_zero(); time.sleep(0.3)
    print(f"zero set at {held:+.4f} (bottom {bottom:+.4f}, residual {np.degrees(bottom-held):+.2f} deg)"
          f" -> mechPos now {m.read_param('mechPos'):+.4f} rad")
    for _ in range(250): cmd(0.0, 0.0, 0.0); time.sleep(0.004)
    print(f"rest after release: {m.read_param('mechPos'):+.4f} rad  (within +/-{np.degrees(np.arcsin(min(1, abs(c)/M))):.0f} deg friction band is normal)")
finally:
    m.stop(); bus.shutdown()
