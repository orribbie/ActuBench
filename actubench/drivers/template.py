"""Driver template. `actubench new mymotor --driver-template` copies this to drivers/mymotor.py.

Fill in the five methods, then try it with no plate on the arm:

    actubench record --motor mymotor --driver drivers/mymotor.py --driver-arg port=/dev/ttyUSB0 ...

Every --driver-arg key=value reaches __init__ as a keyword argument (always a string).
"""

from actubench.drivers import Driver as Base, State


class Driver(Base):
    max_speed = None                      # rad/s, if your drive's speed reading saturates

    def __init__(self, port="/dev/ttyUSB0", id="1"):
        self.port, self.id = port, int(id)

    def connect(self):
        raise NotImplementedError("open the bus")

    def read(self) -> State:
        raise NotImplementedError("return State(q, dq) without moving the motor")

    def enable(self):
        raise NotImplementedError("switch to impedance (MIT) mode and enable")

    def command(self, q_goal, kp, kd) -> State:
        # Units: rad, N.m/rad and N.m.s/rad at the OUTPUT shaft. If your drive wants motor-side
        # values, convert here. A positive command must turn the arm towards positive q.
        raise NotImplementedError("send the setpoint, return State(q, dq, tau, temp)")

    def stop(self):
        raise NotImplementedError("cut torque, and never raise")

    def close(self):
        pass
