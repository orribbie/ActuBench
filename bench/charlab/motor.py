"""Model-aware RobStride motor client over python-can (private protocol)."""
import time

import can

from . import protocol as P
from .models import MODELS
from .registers import ALL_REGISTERS, REGISTERS, RUN_MODE


class MotorError(RuntimeError):
    pass


class RobstrideMotor:
    def __init__(self, bus: can.BusABC, motor_id: int, model: str,
                 host_id: int = 0xFD, timeout: float = 0.05):
        self.bus = bus
        self.motor_id = motor_id
        self.host_id = host_id
        self.spec = MODELS[model]
        self.sc = self.spec.scaling
        self.timeout = timeout
        # side-channel stashes filled while waiting for other replies
        self.last_feedback = None          # protocol.Feedback
        self.last_feedback_t = None        # bus timestamp of that frame
        self.fault_frames = []             # (t, fault_u32, warn_u32)
        self.unmatched = 0
        # TX back-pressure bookkeeping. ENOBUFS on a SocketCAN write means the
        # 32-frame txqueuelen on this gs_usb adapter is full, NOT that anything
        # is broken -- 5 of 23 logged transport aborts were exactly this.
        self.tx_enobufs_retried = 0
        self.tx_enobufs_dropped = 0

    # ---------------- low level ----------------

    def _dispatch(self, m: can.Message):
        ctype, _, _ = P.split_arb_id(m.arbitration_id)
        if ctype == P.T_FEEDBACK:
            self.last_feedback = P.decode_feedback(m, self.sc)
            self.last_feedback_t = m.timestamp
        elif ctype == P.T_FAULT:
            self.fault_frames.append((m.timestamp,) + P.decode_fault_frame(m))
        else:
            self.unmatched += 1

    def _transact(self, frame: can.Message, want_type: int, timeout=None):
        """Send, then collect frames until one of want_type arrives."""
        timeout = timeout or self.timeout
        t_tx = time.monotonic()
        self.bus.send(frame)
        deadline = t_tx + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None, t_tx, None
            m = self.bus.recv(timeout=remaining)
            if m is None:
                return None, t_tx, None
            ctype, data2, _ = P.split_arb_id(m.arbitration_id)
            # Replies carry the source motor ID in data-area-2's low byte.
            # Matching only the communication type can accept a delayed reply
            # from another motor on a shared bus and assign its state to this
            # motor. That is unsafe in a whole-robot controller.
            source_id = data2 & 0xFF
            source_scoped = ctype in (P.T_FEEDBACK, P.T_READ, P.T_FAULT)
            source_matches = not source_scoped or source_id == self.motor_id
            if ctype == want_type and source_matches:
                self._dispatch(m)
                return m, t_tx, time.monotonic()
            if source_matches:
                self._dispatch(m)
            else:
                self.unmatched += 1

    def drain(self, max_frames=64):
        """Non-blocking sweep of pending frames (active reporting, faults)."""
        for _ in range(max_frames):
            m = self.bus.recv(timeout=0)
            if m is None:
                return
            self._dispatch(m)

    # ---------------- parameters ----------------

    def read_param(self, name: str, timeout=None):
        m, _, _ = self._transact(P.frame_read(self.motor_id, self.host_id, name),
                                 P.T_READ, timeout)
        if m is None:
            raise MotorError(f"read {name}: no reply")
        idx, got_name, value = P.decode_read_reply(m)
        if got_name != name:
            raise MotorError(f"read {name}: reply for index 0x{idx:04X}")
        return value

    def write_param(self, name: str, value, timeout=None):
        """Type-18 write; motor answers with a type-2 feedback frame."""
        m, _, _ = self._transact(P.frame_write(self.motor_id, self.host_id, name, value),
                                 P.T_FEEDBACK, timeout)
        if m is None:
            raise MotorError(f"write {name}={value}: no feedback reply")
        return self.last_feedback

    def dump_registers(self, include_obs: bool = True):
        """Read every known register; obs-block failures recorded as None."""
        out = {}
        for name in ALL_REGISTERS if include_obs else REGISTERS:
            try:
                out[name] = self.read_param(name)
            except MotorError:
                out[name] = None
        return out

    # ---------------- state machine ----------------

    def enable(self, verify=True, retries=1):
        """Enable and VERIFY the motor reached Run mode (feedback mode==2).

        Silent enable failure (motor stays in Reset) produces runs where every
        command is accepted but nothing moves -- it cost three garbage RS06 T7
        runs on 2026-07-20. Always verify.
        """
        for attempt in range(retries + 1):
            m, _, _ = self._transact(P.frame_enable(self.motor_id, self.host_id),
                                     P.T_FEEDBACK)
            if m is None:
                raise MotorError("enable: no feedback")
            fb = self.last_feedback
            if not verify or (fb is not None and fb.mode == 2):
                return fb
            if fb is not None and fb.fault_bits:
                self.stop(clear_fault=True)
                time.sleep(0.05)
            time.sleep(0.1)
        raise MotorError(
            f"enable: motor not in Run mode after {retries + 1} attempts "
            f"(mode={getattr(self.last_feedback, 'mode', None)}, "
            f"faults={self.last_feedback.faults() if self.last_feedback else None})")

    def stop(self, clear_fault: bool = False):
        m, _, _ = self._transact(P.frame_stop(self.motor_id, self.host_id, clear_fault),
                                 P.T_FEEDBACK)
        return self.last_feedback if m is not None else None

    def stop_nowait(self, clear_fault: bool = False):
        """Send a type-4 stop immediately, without waiting for feedback.

        Whole-robot E-stop paths use this method in repeated rounds so one
        missing motor cannot delay stopping the other thirteen.
        """
        frame = P.frame_stop(self.motor_id, self.host_id, clear_fault)
        t_tx = time.monotonic()
        self.bus.send(frame)
        return t_tx

    def set_mode(self, mode: str):
        """Per manual: stop before switching modes."""
        self.stop()
        self.write_param("run_mode", RUN_MODE[mode])

    def set_zero(self):
        m, _, _ = self._transact(P.frame_set_zero(self.motor_id, self.host_id), P.T_FEEDBACK)
        return self.last_feedback if m is not None else None

    def set_active_report(self, enable: bool, interval_ms: int = 10):
        if enable:
            # EPScan_time: 1 = 10 ms, each +1 adds 5 ms
            ticks = max(1, 1 + (interval_ms - 10) // 5)
            self.write_param("EPScan_time", ticks)
        self.bus.send(P.frame_report(self.motor_id, self.host_id, enable))
        time.sleep(0.05)
        self.drain()

    # ---------------- commands ----------------

    def op_command(self, pos=0.0, vel=0.0, kp=0.0, kd=0.0, tau_ff=0.0, timeout=None):
        """Operation (MIT) command; returns (Feedback|None, t_tx, t_rx)."""
        f = P.frame_op(self.motor_id, self.sc, pos, vel, kp, kd, tau_ff)
        m, t_tx, t_rx = self._transact(f, P.T_FEEDBACK, timeout)
        return (self.last_feedback if m is not None else None), t_tx, t_rx

    def op_command_nowait(self, pos=0.0, vel=0.0, kp=0.0, kd=0.0, tau_ff=0.0):
        """Send one MIT frame and return immediately without receiving feedback.

        The real-time controller uses a separate background reader for feedback.
        Calling ``op_command`` in a 14-motor loop serializes command and feedback
        transactions and cannot meet the 20 ms control budget.
        """
        frame = P.frame_op(self.motor_id, self.sc, pos, vel, kp, kd, tau_ff)
        t_tx = time.monotonic()
        self.send_backpressured(frame)
        return t_tx

    # Retries are deliberately few and the wait deliberately short: 14 motors
    # share a 20 ms tick, so the worst case here is 14 * 2 * 150 us = 4.2 ms,
    # and in practice only the motor that hit the full queue pays anything.
    TX_RETRIES = 2
    TX_RETRY_WAIT_S = 150e-6

    def send_backpressured(self, frame) -> bool:
        """Send one frame, tolerating a full TX queue. True if it went out.

        ENOBUFS (errno 105) means the kernel's txqueuelen is momentarily full.
        The queue drains at the bus rate -- 32 frames of ~130 bits at 1 Mbit/s
        is ~4 ms -- so a couple of short retries clears it. If it still will not
        go, the frame is DROPPED and counted rather than raising: at 50 Hz the
        motor simply holds its previous setpoint for one more tick, which is a
        far smaller disturbance than aborting the run and damping the robot
        down mid-stance. Any other CAN error is re-raised untouched.
        """
        for attempt in range(self.TX_RETRIES + 1):
            try:
                self.bus.send(frame)
                return True
            except Exception as exc:                      # noqa: BLE001
                enobufs = (getattr(exc, "error_code", None) == 105
                           or "No buffer space" in str(exc))
                if not enobufs:
                    raise
                if attempt == self.TX_RETRIES:
                    self.tx_enobufs_dropped += 1
                    return False
                self.tx_enobufs_retried += 1
                time.sleep(self.TX_RETRY_WAIT_S)
        return False

    def current_command(self, iq: float):
        return self.write_param("iq_ref", float(iq))

    def velocity_command(self, spd: float):
        return self.write_param("spd_ref", float(spd))

    # ---------------- convenience ----------------

    def snapshot_slow(self):
        """Float32 calibration-grade poll (documented 0x7000 registers)."""
        out = {}
        for name in ("mechPos", "mechVel", "iqf", "VBUS"):
            try:
                out[name] = self.read_param(name)
            except MotorError:
                out[name] = float("nan")
        return out

    def ping(self):
        try:
            self.read_param("mechPos")
            return True
        except MotorError:
            return False
