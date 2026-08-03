"""CAN bus factory.

Preferred: SocketCAN (built-in mttcan controller or a gs_usb/candleLight
adapter bound as can0). Fallback: the official RobStride USB-CAN adapter via
its serial 'AT' protocol on a Linux tty device.
"""
import struct
import time

import can
import serial


def open_bus(iface: str = "socketcan", channel: str = "can0",
             bitrate: int = 1000000, tty_baud: int = 921600) -> can.BusABC:
    if iface == "socketcan":
        return can.Bus(interface="socketcan", channel=channel)
    if iface == "robstride_adapter":
        return RobStrideSerialBus(channel=channel, baudrate=tty_baud)
    if iface in ("slcan", "gs_usb", "seeedstudio"):
        kwargs = {"interface": iface, "channel": channel, "bitrate": bitrate}
        if iface == "slcan":
            kwargs["tty_baudrate"] = tty_baud
        return can.Bus(**kwargs)
    raise ValueError(f"unknown iface {iface}")


class RobStrideSerialBus(can.BusABC):
    """Official RobStride USB-CAN adapter ('AT' serial framing).

    Frame: 'AT' + 4-byte BE address + DLC + data + '\r\n',
    address = (can_id << 3) | 0x04 for 29-bit extended frames.

    NOTE: host-side timestamps only, ~1 ms class latency; use SocketCAN for the
    500 Hz tests (T0 latency, T5/T6/T8). This bridge is fine for <=100 Hz runs.
    """

    def __init__(self, channel, baudrate=921600, timeout=0.1, **kwargs):
        self.channel_info = f"RobStride serial CAN bridge on {channel}"
        self.ser = serial.Serial(port=channel, baudrate=baudrate,
                                 timeout=timeout, rtscts=False)
        self.ser.reset_input_buffer()
        self.ser.reset_output_buffer()
        super().__init__(channel, **kwargs)

    def send(self, m, timeout=None):
        if not m.is_extended_id:
            raise ValueError("RobStride motors use extended 29-bit IDs only")
        addr = (m.arbitration_id << 3) | 0x04
        pkt = b"AT" + struct.pack(">I", addr) + bytes([m.dlc]) + bytes(m.data) + b"\r\n"
        self.ser.write(pkt)
        self.ser.flush()

    def _recv_internal(self, timeout):
        deadline = None if timeout is None else time.monotonic() + timeout
        self.ser.timeout = timeout if timeout is not None else 0.1
        while True:
            if deadline is not None and time.monotonic() > deadline:
                return None, False
            b = self.ser.read(1)
            if not b:
                return None, False
            if b != b"A":
                continue
            if self.ser.read(1) != b"T":
                continue
            header = self.ser.read(5)
            if len(header) < 5:
                continue
            addr = struct.unpack(">I", header[:4])[0]
            dlc = header[4]
            if dlc > 8:
                continue
            rest = self.ser.read(dlc + 2)
            if len(rest) < dlc + 2 or rest[dlc:] != b"\r\n":
                continue
            m = can.Message(timestamp=time.time(),
                            arbitration_id=(addr & ~0x07) >> 3,
                            is_extended_id=True, dlc=dlc, data=rest[:dlc])
            return m, False

    def shutdown(self):
        super().shutdown()
        self.ser.close()
