"""What ActuBench needs from a motor drive. Subclass `Driver` to support yours (see template.py)."""

from __future__ import annotations

import time
from dataclasses import dataclass


@dataclass
class State:
    """One reading, at the output shaft. Positive torque must increase `q`."""
    q: float                      # angle [rad]
    dq: float                     # speed [rad/s]
    tau: float = 0.0              # the drive's own torque reading [N.m]; stored, never fitted
    temp: float | None = None     # [deg C], used only for the over-temperature stop


class Driver:
    """The drive must run  torque = kp * (q_goal - q) - kd * dq  itself, with kp and kd in
    N.m/rad and N.m.s/rad at the output shaft. This is often called MIT or impedance mode."""

    max_speed: float | None = None     # fastest speed the drive can report [rad/s]

    def connect(self): ...

    def read(self) -> State:
        """Read the state without moving. Called before `enable`."""
        raise NotImplementedError

    def enable(self): ...

    def command(self, q_goal: float, kp: float, kd: float) -> State:
        """Send one setpoint and return the newest state. Must return within one sample period."""
        raise NotImplementedError

    def coast(self) -> State:
        """Zero torque, still reporting. The arm must swing freely: no braking, no shorted phases."""
        return self.command(0.0, 0.0, 0.0)

    def stop(self):
        """Cut torque. Called at the end of every run and on every abort, so it must not raise."""
        raise NotImplementedError

    def close(self): ...

    def flush(self):
        """Drop any queued replies, so the next state is a fresh one."""

    # Overridden by the simulated motor, which runs on its own clock.
    def now(self) -> float:
        return time.monotonic()

    def sleep(self, seconds: float):
        if seconds > 0:
            time.sleep(seconds)
