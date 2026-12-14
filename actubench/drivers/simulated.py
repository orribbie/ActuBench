"""A pretend motor on a pretend bench, for trying the whole procedure without hardware.

It runs its own 1 kHz loop on a virtual clock, so recordings finish in a fraction of real time. Its
true parameters are known, which makes it a test of the method as well.
"""

from __future__ import annotations

import numpy as np

from .base import Driver as Base, State

TRUE = dict(armature=0.024, torque_scale=1.15, Fc=0.18, Fs=0.30, vs=0.12, b=0.02, k_radial=0.004,
            k_gravity=0.0, k_motor=0.0, delay=0.001, tau_limit=20.0)


class Driver(Base):
    def __init__(self, mass="0", arm_mass="0", length="0.1", tip_inertia="0", zero="0.0", seed="0",
                 noise="0.0003", **true):
        from ..actuator import Actuator
        p = {**TRUE, **{k: float(v) for k, v in true.items()}}
        self.act = Actuator("simulated", **p)
        self.m, self.a, self.L = float(mass), float(arm_mass), float(length)
        self.J = p["armature"] + (self.m + self.a / 3) * self.L ** 2 + float(tip_inertia)
        self.W = (self.m + self.a) * 9.80665
        self.zero = float(zero)                        # encoder reading when the arm hangs down
        self.rng, self.noise = np.random.default_rng(int(seed)), float(noise)
        self.x, self.v, self.t = 0.0, 0.0, 0.0
        self.queue, self.cmd, self.tau = [], (0.0, 0.0, 0.0), 0.0

    def _advance(self, seconds, h=0.001):
        for _ in range(int(round(seconds / h))):
            while self.queue and self.queue[0][0] <= self.t + 1e-9:
                self.cmd = self.queue.pop(0)[1]
            goal, kp, kd = self.cmd
            self.tau = float(self.act.motor_torque(self.x + self.zero, self.v, goal, kp, kd))
            grav = (self.m + self.a / 2) * 9.80665 * self.L * np.sin(self.x)
            F = self.act.friction_limit(self.v, self.tau, grav, self.W)
            self.v = float(self.act.step_velocity(self.v, self.tau - grav, self.J, h, F))
            self.x += self.v * h
            self.t += h

    def read(self):
        n = self.noise * self.rng.standard_normal(2)
        return State(self.x + self.zero + n[0], self.v + 20 * n[1], self.tau / self.act.torque_scale, 25.0)

    def command(self, q_goal, kp, kd):
        state = self.read()
        self.queue.append((self.t + self.act.delay, (q_goal, kp, kd)))
        return state

    def stop(self):
        self.queue, self.cmd = [], (0.0, 0.0, 0.0)

    def now(self):
        return self.t

    def sleep(self, seconds):
        self._advance(max(seconds, 0.0))
