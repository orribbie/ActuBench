"""Robstride RS03, RS06 and EL05 over CAN, using the charlab driver in bench/.

    --driver robstride --driver-arg model=rs06 --driver-arg id=1
    --driver-arg iface=robstride_adapter --driver-arg channel=/dev/ttyUSB0      (USB adapter)

Torque-off is a zero-gain frame, so the drive stays enabled but asks for no current.
"""

import os
import sys

from .base import Driver as Base, State


class Driver(Base):
    def __init__(self, model="rs06", id="1", iface="socketcan", channel="can0"):
        bench = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "bench")
        if not os.path.isdir(os.path.join(bench, "charlab")):
            raise ImportError("the Robstride driver needs bench/charlab: run from a clone of the repository")
        if bench not in sys.path:
            sys.path.insert(0, bench)
        from charlab.models import MODELS
        self.model, self.id, self.iface, self.channel = model, int(id), iface, channel
        self.max_speed = MODELS[model].scaling.v_max
        self.bus = self.motor = None

    def connect(self):
        from charlab.bus import open_bus
        from charlab.motor import RobstrideMotor
        self.bus = open_bus(self.iface, self.channel)
        self.motor = RobstrideMotor(self.bus, self.id, self.model)
        self.motor.ping()

    def read(self):
        return State(self.motor.read_param("mechPos"), 0.0)

    def enable(self):
        self.motor.enable()

    def command(self, q_goal, kp, kd):
        fb, _, _ = self.motor.op_command(pos=q_goal, vel=0.0, kp=kp, kd=kd, tau_ff=0.0)
        return None if fb is None else State(fb.pos, fb.vel, fb.tau, fb.temp)

    def stop(self):
        if self.motor is not None:
            self.motor.stop()

    def close(self):
        if self.bus is not None:
            self.bus.shutdown()

    def flush(self):
        self.motor.drain(100000)
