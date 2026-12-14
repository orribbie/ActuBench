# Copyright 2025 Marc Duclusaud & Grégoire Passault

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at:

#     http://www.apache.org/licenses/LICENSE-2.0
#
# From BAM, https://github.com/Rhoban/bam. Modified for ActuBench: kept the four identification
# motions, dropped the others, added SlowSweep, MOTIONS and MAX_SPEED.

import numpy as np


def cubic_interpolate(keyframes: list, t: float) -> float:
    """Interpolate a scalar signal through a list of keyframes with cubic splines.

    Each keyframe is a triplet ``(t, x, x')`` where ``t`` is the time, ``x``
    the value, and ``x'`` the desired first derivative at that point.

    :param keyframes: List of ``[t, x, dx/dt]`` triplets, sorted by time.
    :param t: Query time.
    :returns: Interpolated value at time ``t``.
    """
    if t < keyframes[0][0]:
        return keyframes[0][1]
    if t > keyframes[-1][0]:
        return keyframes[-1][1]

    for i in range(len(keyframes) - 1):
        if keyframes[i][0] <= t <= keyframes[i + 1][0]:
            t0, x0, x0p = keyframes[i]
            t1, x1, x1p = keyframes[i + 1]

            A = [
                [1, t0, t0**2, t0**3],
                [0, 1, 2 * t0, 3 * t0**2],
                [1, t1, t1**2, t1**3],
                [0, 1, 2 * t1, 3 * t1**2],
            ]
            b = [x0, x0p, x1, x1p]
            w = np.linalg.solve(A, b)

            return w[0] + w[1] * t + w[2] * t**2 + w[3] * t**3


class Trajectory:
    """Abstract base class for identification trajectories.

    A trajectory is a callable that maps a time ``t`` to a target angle and a
    torque-enable flag.  All built-in trajectories run for 6 seconds.
    """

    duration: float = None

    def __call__(self, t: float) -> tuple[float, bool]:
        """Return ``(angle [rad], torque_enable)`` at time ``t``.

        :param t: Time since the start of the trajectory [s].
        """
        raise NotImplementedError


class LiftAndDrop(Trajectory):
    """Cubic move to −π/2 over 2 s, then torque disabled (gravity drop).

    Useful for identifying backdrivability and Stribeck effects at very low
    speed, as the arm falls freely under gravity after the motor is released.
    """

    duration = 6.0

    def __call__(self, t: float) -> tuple[float, bool]:
        keyframes = [[0.0, 0.0, 0.0], [2.0, -np.pi / 2, 0.0]]
        angle = cubic_interpolate(keyframes, t)
        enable = t < 2.0
        return angle, enable


class SinusTimeSquare(Trajectory):
    """Progressively faster sinusoidal trajectory: :math:`\\sin(t^2)`.

    General-purpose trajectory that sweeps a wide velocity range in a single
    run.  Recommended as the primary identification trajectory.
    """

    duration = 6.0

    def __call__(self, t: float) -> tuple[float, bool]:
        return np.sin(t**2), True


class UpAndDown(Trajectory):
    """Slow cubic path 0 → π/2 → 0.8·π/2.

    Emphasises static friction and load-dependent effects at low to medium
    speed.
    """

    duration = 6.0

    def __call__(self, t: float) -> tuple[float, bool]:
        keyframes = [
            [0.0, 0.0, 0.0],
            [3.0, np.pi / 2, 0.0],
            [6.0, 0.8 * np.pi / 2, 0.0],
        ]
        return cubic_interpolate(keyframes, t), True

class SinSin(Trajectory):
    """Multi-frequency trajectory: :math:`\\sin(t)\\cdot\\pi/2 + \\sin(5t)\\cdot 0.5\\cdot\\sin(2t)`.

    Rich spectral content covers a broad range of velocities and accelerations.
    """

    duration = 6.0

    def __call__(self, t: float) -> tuple[float, bool]:
        angle = np.sin(t) * np.pi / 2 + np.sin(5.0 * t) * 0.5 * np.sin(t * 2.0)
        return angle, True


class SlowSweep(Trajectory):
    """Constant-speed sweep through the bottom and back, for measuring the torque scale.

    Friction opposes the motion both ways, so averaging the two directions cancels it and leaves
    gravity. The sweep is relative to `center`, the angle where the arm hangs.
    """

    def __init__(self, span: float = 1.2, speed: float = 0.3, cycles: int = 2, center: float = 0.0):
        self.span, self.speed, self.cycles, self.center = span, speed, cycles, center
        self.duration = 4.0 * cycles * span / speed

    def __call__(self, t: float) -> tuple[float, bool]:
        x = (t * self.speed / self.span) % 4.0               # 0..4 over one cycle
        y = x if x < 1 else (2 - x if x < 3 else x - 4)
        return self.center + self.span * y, True


#: The four identification motions, 6 s each.
MOTIONS: dict[str, Trajectory] = {
    "up_and_down": UpAndDown(),
    "sin_sin": SinSin(),
    "lift_and_drop": LiftAndDrop(),
    "sin_time_square": SinusTimeSquare(),
}

#: Abort speeds [rad/s], set above what each motion asks for (about 1.2, 5, 10 and 12).
MAX_SPEED = {"up_and_down": 6.0, "sin_sin": 12.0, "lift_and_drop": 15.0, "sin_time_square": 25.0,
             "slow_sweep": 4.0}
