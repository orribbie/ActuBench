# Model equations

Rigid pendulum driven by a Robstride drive running the MIT-mode PD, with stick/slip friction.
This file documents exactly what `actubench/sim.py` integrates. Symbols in `code` are parameter names
as they appear in params files.

## Bench geometry (from each log header)

| symbol | header key | meaning |
|---|---|---|
| m | `mass` | tip mass (plates + link hardware) [kg] |
| a | `arm_mass` | EFFECTIVE arm mass, a = 2 m_arm x_com / L [kg] |
| L | `length` | nominal tip radius [m] |
| I_tip | `tip_inertia` | plate's own inertia about its centre [kg.m^2] |
| kp, kd | `kp`, `kd` | firmware MIT gains (command-frame fields) |

Per-mounting tip-radius scale `s` (only in variant A4L, for mountings listed in
`length_scale_mounts`; otherwise s = 1): the TIP MASS sits at s L. The arm itself is unchanged
(its gravity torque a/2 g L = m_arm g x_com does not depend on where the tip mass is bolted).

    G     = (m s + a/2) g L                                  gravity amplitude [N.m]
    J_tot = armature + (m s^2 + a/3) L^2 + I_tip             total inertia [kg.m^2]
    W     = (m + a) g                                        radial bearing load [N]

(a/3 L^2 is the uniform-rod inertia m_arm L^2/3 written with the effective arm mass, as in
BAM's `Pendulum`.) A radius error (s != 1) changes gravity ~ s and tip inertia ~ s^2 together; a
torque-scale error (r) changes gravity-vs-control balance but not inertia. In principle that lets the motion
tell the two apart. In practice it did not settle the question for the two RS06 sessions (see results.md).

## Equation of motion

State per log: encoder angle q (the logged frame) and dq. Physical angle from hanging-down is
q + delta_mount (`delta[<mount>]`, or one global `delta` in A0).

    J_tot qdd = tau_m - G sin(q + delta) - tau_f

### Control law (kd-scaled)

The MIT command always carries a zero velocity setpoint, so the firmware torque command is

    u     = clip( kp (goal(t - delay) - q) - kd dq ,  -tau_fw_max, +tau_fw_max )   [firmware units]
    tau_m = r_session * u * en(t - delay)                                          [N.m, true]

* `goal` is the logged `goal_position` (the setpoint actually sent), never a regenerated trajectory.
* en = torque_enable; torque off (en = 0) is a zero-gain frame: tau_m = 0, free swing.
* `delay` (s): goal and torque_enable are read at t - delay, once per sub-step. With flag `zoh` (the
  released models) each 4 ms command is held until the next one arrives, as the drive does. Without it
  they are linearly interpolated between samples (en re-thresholded at 0.5). With `zoh`, delay acts in whole
  sub-steps: every value between 0 and 2 ms gives exactly the same motion, so the RS03 and RS06 fits only
  say "under 2 ms". The digits in their files carry no information.
* r = true torque per firmware torque unit (~ 1/K, K = reported/true gravity torque from the
  quasi-static sweeps). It scales the WHOLE clamped PD output, kp and kd terms alike (scaling kp only, as
  BAM's Unitree actuator does, fitted clearly worse on these drives).
* tau_fw_max is fixed at the drive limit (RS03 60, RS06 36, EL05 6 firmware units). It isn't fitted, because
  RS03 and RS06 never went above a fifth of it, and only one EL05 recording reached it.
* r per session: fixed at 1/K from the config (`sessions.<date>.K` or `.r`), or free
  (`r[<session>]`, bounds `bounds.r`). A session with no K/r in the config is always free.

### Friction (budget with stick/slip)

Friction is a *budget* F >= 0: the largest torque friction can exert this step.

    Lload = k_g |G sin(q + delta)|  +  k_r W  +  k_m |tau_m|                    (A3+)
    F(dq) = Fc + Lload + b |dq| + (dFs + c_ls Lload) exp( -(|dq| / vs)^alpha )
    F    *= foff   while torque is off                                          (A6 only)

| term | param | meaning |
|---|---|---|
| Fc | `Fc` | Coulomb (sliding) friction [N.m] |
| Fs = Fc + dFs | `dFs` | static breakaway level at rest, Fs >= Fc by construction [N.m] |
| vs, alpha | `vs`, `alpha` | Stribeck velocity [rad/s] and shape (alpha fixed at 2 unless flag `alpha_free`) |
| b | `b` | viscous [N.m.s/rad] |
| k_g | `k_g` | friction proportional to the gravity torque carried by the gearbox [-] |
| k_r | `k_r` | friction proportional to the radial bearing load (m + a) g [N.m/N] |
| k_m | `k_m` | friction proportional to the motor torque [-] |
| c_ls | `c_ls` | (flag `load_static`, off by default) extra STATIC-only load gain: the stiction bump grows with load [-] |
| foff | `foff` | (flag `off_scale`) friction multiplier while torque is off [-] |

k_g and k_r are separable because RS06 has two radii: |G sin| ~ m L, W ~ m. On a single radius
(RS03) they are separated only through the angle dependence of |G sin q| and the arm-only rows.

At rest (dq = 0) the budget is the static level Fs + (1 + c_ls) Lload; while sliding it decays to
the Coulomb level Fc + Lload (+ b|dq|).

### Stick/slip step (the method is BAM's)

Per sub-step of length h = dt / substeps (dt = 4 ms):

    net      = tau_m - G sin(q + delta)
    tau_stop = J_tot dq / h + net            # torque that brings dq to exactly 0 within this step
    if |tau_stop| <= F:   dq = 0             # stick: friction can stop the motion (or keep it stopped)
    else:                 dq = dq + (net - sign(tau_stop) F) h / J_tot     # slip
    dq = clip(dq, -100, 100)
    q  = q + dq h                            # semi-implicit Euler

Equivalently tau_f = sign(tau_stop) min(|tau_stop|, F): friction can at most stop the joint within
the step, never reverse it, so it never adds energy (tests/test_stickslip.py checks this per step
and over whole releases). A joint at rest stays stuck while |net| <= static level; a released arm
falls only if G |sin(q_release + delta)| (1 - k_g) > Fs + k_r W (torque off).

### Integration

Fixed 4 ms grid (the logs are resampled onto it) with `substeps` sub-steps. A0 uses 1 (exactly
BAM). A1+ use 2 (2 ms): the high-gain recordings have kd r h / J up to ~2 at h = 4 ms, which is at the edge
of explicit-damping stability, and the real drive runs its PD loop much faster than 250 Hz.

## Objective

Mean over the included logs of the per-log position MAE in degrees over the whole log (driven and
free-swing frames; `--w-free` reweights the torque-off frames). The stuck/fell bifurcation logs
from the config are excluded by default and scored separately as a classification: a drop is
"fell" if the arm moves more than `stuck_threshold_deg` (10 deg) from the release angle during the
free segment, otherwise "stuck"; the evaluator checks the model's outcome against the measured one.

## Variants (flags in `actubench/model.py`)

| variant | zero | torque scale | friction | substeps |
|---|---|---|---|---|
| A0 | one global delta | one global r fixed at 1/K of `a0_scale_session` | Fc + viscous b | 1 |
| A1 | delta per mounting | r per session, fixed at 1/K (free if the config has no K) | Fc + b | 2 |
| A2 | per mounting | per session fixed | + static Fs = Fc + dFs, Stribeck (vs, alpha = 2) | 2 |
| A3 | per mounting | per session fixed | + load terms k_g, k_r, k_m | 2 |
| A4 | per mounting | r per session FREE | as A3 | 2 |
| A4L | per mounting | r per session free, but the `length_scale_mounts` (RS06, 2026-09-08) get a free tip-radius scale s and share the r of `a0_scale_session` (2026-09-24) | as A3 | 2 |
| **A5** | per mounting | per session fixed | as A3, with `zoh`. **Released RS03 model** | 2 |
| **A6** | per mounting | as A4L | as A3, with `zoh` and `off_scale`. **Released RS06 model** | 2 |
| **A7** | per mounting | per session fixed | as A3, without the breakaway term. **Released EL05 model** | 2 |

A0 is BAM's m1 (sliding plus viscous friction) with the torque scale applied to the whole PD output. It
matches BAM's own simulator to rounding error (`tests/test_baseline.py`) and is the baseline in the README.

Every flag can be overridden on the command line (`--flag stribeck=1 --flag substeps=4`,
`--flag alpha_free=1`, `--flag load_static=1`, `--flag delay_free=0`), and any parameter can be
pinned (`--fix k_m=0`).

## Baseline simulator (`actubench/compat.py`)

A vectorized port of BAM's simulator and friction models m1 to m6, with Robstride control laws. It scores
BAM parameter files on the same recordings. `rs03` and `rs06` scale kp only; `rs03kd` scales the whole PD
output.
