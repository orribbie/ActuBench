"""RobStride parameter registers (private protocol, comm types 17/18).

Sources: RS06/RS03/EL05 User Manuals 260713, sections 3.3.4 (0x0000/0x2000/0x3000
function-code table) and 4.1.15 (0x7000 read/write single-parameter list).

Each entry: name -> (index, dtype, writable, description)
dtype in {"f32", "u8", "s16", "u16", "u32"} -- all little-endian in bytes 4..7
of the type-17/18 payload.

The 0x7000 block is the documented runtime RW interface (use these by default).
The 0x3000 block are Motor-Studio observation registers; reading them over
type 17 is EXPERIMENTAL (verify during T0 register dump -- if reads time out or
return garbage, rely on the 0x7000 block + the type-2 feedback frame instead).
"""

REGISTERS = {
    # ---- 0x7000 runtime block (documented in manual 4.1.15) ----
    "run_mode":      (0x7005, "u8",  True,  "0 op / 1 PP / 2 velocity / 3 current / 5 CSP"),
    "iq_ref":        (0x7006, "f32", True,  "current mode Iq command [A]"),
    "spd_ref":       (0x700A, "f32", True,  "velocity mode speed command [rad/s]"),
    "limit_torque":  (0x700B, "f32", True,  "torque limit [Nm] (DO NOT RAISE)"),
    "cur_kp":        (0x7010, "f32", True,  "current loop Kp"),
    "cur_ki":        (0x7011, "f32", True,  "current loop Ki"),
    "cur_filt_gain": (0x7014, "f32", True,  "current filter gain 0..1"),
    "loc_ref":       (0x7016, "f32", True,  "position mode target [rad] (load side -- verify in T0)"),
    "limit_spd":     (0x7017, "f32", True,  "CSP mode speed limit [rad/s]"),
    "limit_cur":     (0x7018, "f32", True,  "velocity/position mode current limit [A]"),
    "mechPos":       (0x7019, "f32", False, "load-side mechanical angle [rad] (float32)"),
    "iqf":           (0x701A, "f32", False, "filtered iq [A]"),
    "mechVel":       (0x701B, "f32", False, "load-side speed [rad/s] (float32)"),
    "VBUS":          (0x701C, "f32", False, "bus voltage [V]"),
    "loc_kp":        (0x701E, "f32", True,  "position loop Kp"),
    "spd_kp":        (0x701F, "f32", True,  "velocity loop Kp"),
    "spd_ki":        (0x7020, "f32", True,  "velocity loop Ki"),
    "spd_filt_gain": (0x7021, "f32", True,  "velocity feedback filter gain 0..1"),
    "acc_rad":       (0x7022, "f32", True,  "velocity mode acceleration [rad/s^2]"),
    "vel_max":       (0x7024, "f32", True,  "PP mode speed [rad/s]"),
    "acc_set":       (0x7025, "f32", True,  "PP mode acceleration [rad/s^2]"),
    "EPScan_time":   (0x7026, "u16", True,  "active report interval: 1=10ms, +1=+5ms"),
    "canTimeout":    (0x7028, "u32", True,  "CAN watchdog threshold, 20000 = 1 s, 0 = off"),
    "zero_sta":      (0x7029, "u8",  True,  "power-on range flag: 0 -> 0..2pi, 1 -> -pi..pi"),
    "damper":        (0x702A, "u8",  True,  "post-power-off anti-backdrive damper switch"),
    "add_offset":    (0x702B, "f32", True,  "position zero offset [rad]"),
    "alveolous_open":(0x702C, "u8",  True,  "cogging compensation switch"),
    "iq_test":       (0x702D, "u8",  True,  "init calibration switch"),
    "dcc_set":       (0x702E, "f32", True,  "PP mode deceleration [rad/s^2]"),
}

# ---- 0x3000 observation block (EXPERIMENTAL over type 17; from manual 3.3.4) ----
REGISTERS_OBS = {
    "encoderRaw":    (0x3004, "s16", False, "magnetic encoder raw sample (14-bit)"),
    "mcuTemp":       (0x3005, "s16", False, "MCU temperature x10 [0.1 C]"),
    "motorTemp":     (0x3006, "s16", False, "motor NTC temperature x10 [0.1 C]"),
    "vbus_raw":      (0x300C, "f32", False, "bus voltage [V]"),
    "boardTemp":     (0x301F, "s16", False, "driver board temperature x10 [0.1 C]"),
    "iq_raw":        (0x3020, "f32", False, "iq original value [A]"),
    "faultSta":      (0x3022, "u32", False, "fault status bits"),
    "warnSta":       (0x3023, "u32", False, "warning status bits"),
    "torque_fdb":    (0x302D, "f32", False, "torque feedback estimate [Nm]"),
    "rotation":      (0x3014, "s16", False, "turn count"),
}

ALL_REGISTERS = {**REGISTERS, **REGISTERS_OBS}

RUN_MODE = {"op": 0, "pp": 1, "velocity": 2, "current": 3, "csp": 5}

# Fault bits carried in the type-2 feedback frame ID (bits 16..21 of the 29-bit ID)
FEEDBACK_FAULT_BITS = {
    0: "undervoltage",
    1: "three_phase_overcurrent",
    2: "overtemperature",
    3: "magnetic_coding_fault",
    4: "gridlock_overload",   # stall overload
    5: "uncalibrated",
}
