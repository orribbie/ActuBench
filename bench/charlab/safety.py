"""Software safety supervisor.

The supervisor trips BEFORE firmware protection (never rely on the motor's own
overtemperature/torque protection as the test safety net -- manual forbids
touching those registers anyway).

Trip action (config `estop_mode`):
  coast : type-4 stop (motor de-energizes, coasts)
  damp  : 1 s of zero-position-gain / kd-only op command (damped stop, for
          lever tests with a raised mass), then type-4 stop.
"""
import time
from dataclasses import dataclass, field


@dataclass
class Limits:
    pos_min: float = -1e9      # rad
    pos_max: float = 1e9
    vel_max: float = 5.0       # rad/s
    tau_max: float = 2.0       # Nm (|feedback torque|)
    temp_max: float = 80.0     # deg C (motor NTC via feedback frame)
    temp_start_max: float = 40.0
    max_duration: float = 600.0  # s, absolute test cap
    vbus_min: float = 44.0
    vbus_max: float = 60.0     # max allowable for rs03/rs06/el05; firmware faults here


@dataclass
class Supervisor:
    limits: Limits
    estop_mode: str = "coast"
    estop_kd: float = 1.0
    tripped: bool = False
    trip_reason: str = ""
    t_start: float = field(default_factory=time.monotonic)

    def check_feedback(self, fb) -> str:
        if fb is None:
            return ""
        L = self.limits
        if fb.fault_bits:
            return f"motor fault bits: {fb.faults()}"
        if not (L.pos_min <= fb.pos <= L.pos_max):
            return f"position {fb.pos:.3f} outside [{L.pos_min}, {L.pos_max}]"
        if abs(fb.vel) > L.vel_max:
            return f"velocity {fb.vel:.2f} > {L.vel_max}"
        if abs(fb.tau) > L.tau_max:
            return f"torque {fb.tau:.2f} > {L.tau_max}"
        if fb.temp > L.temp_max:
            return f"temperature {fb.temp:.1f} > {L.temp_max}"
        return ""

    def check_slow(self, slow: dict) -> str:
        v = slow.get("VBUS")
        if v is not None and v == v and v > 1.0:  # nan/0 guard
            if not (self.limits.vbus_min <= v <= self.limits.vbus_max):
                return f"VBUS {v:.1f} outside [{self.limits.vbus_min}, {self.limits.vbus_max}]"
        return ""

    def check_time(self) -> str:
        if time.monotonic() - self.t_start > self.limits.max_duration:
            return f"max_duration {self.limits.max_duration}s exceeded"
        return ""

    def trip(self, motor, reason: str, log=None):
        self.tripped = True
        self.trip_reason = reason
        if log is not None:
            log.event(f"ESTOP: {reason}")
        try:
            if self.estop_mode == "damp":
                t_end = time.monotonic() + 1.0
                while time.monotonic() < t_end:
                    motor.op_command(pos=0, vel=0, kp=0.0, kd=self.estop_kd,
                                     tau_ff=0.0, timeout=0.02)
                    time.sleep(0.005)
        finally:
            for _ in range(3):
                try:
                    motor.stop()
                    break
                except Exception:
                    time.sleep(0.02)


def preflight(motor, sup: Supervisor, expect_vbus: float, log) -> None:
    """Run before enabling anything. Raises RuntimeError on failure."""
    if not motor.ping():
        raise RuntimeError("motor does not respond to parameter reads")
    slow = motor.snapshot_slow()
    log.event(f"preflight slow poll: {slow}")
    vbus = slow.get("VBUS", float("nan"))
    if not (sup.limits.vbus_min <= vbus <= sup.limits.vbus_max):
        raise RuntimeError(
            f"VBUS {vbus:.1f} V outside [{sup.limits.vbus_min}, {sup.limits.vbus_max}] "
            f"(PSU set to {expect_vbus} V?)")
    # temperature/fault check via a stop frame's feedback (does not energize the motor)
    fb = motor.stop()
    if fb is not None:
        log.event(f"preflight feedback: pos={fb.pos:.4f} vel={fb.vel:.4f} "
                  f"tau={fb.tau:.3f} temp={fb.temp:.1f} mode={fb.mode} "
                  f"faults={fb.faults()}")
        if fb.fault_bits:
            # one automatic clear attempt (latched OV after a regen event is the
            # common case); anything that survives it is a real problem
            log.event(f"preflight: faults {fb.faults()} present -- attempting clear")
            fb = motor.stop(clear_fault=True)
            time.sleep(0.1)
            fb = motor.stop()
            if fb is not None and fb.fault_bits:
                raise RuntimeError(
                    f"motor reports faults after clear attempt: {fb.faults()}")
            log.event("preflight: faults cleared")
        if fb.temp > sup.limits.temp_start_max:
            raise RuntimeError(
                f"start temperature {fb.temp:.1f} C > {sup.limits.temp_start_max} C: "
                "let the motor cool down")
    # arm the motor-side CAN watchdog (host crash => motor resets). 2000 = 100 ms
    try:
        motor.write_param("canTimeout", 2000)
        log.event("canTimeout armed (100 ms)")
    except Exception as e:
        log.event(f"WARNING: could not arm canTimeout: {e}")
