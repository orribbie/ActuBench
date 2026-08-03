"""RobStride private CAN protocol: frame encode/decode.

29-bit extended ID layout (manual section 4):
    bits 28..24 : communication type
    bits 23..8  : data area 2 (16 bits)
    bits 7..0   : destination address

Worked example from the manual (read loc_kp on motor 0x7F from host 0xFD):
    ID = 0x11 << 24 | 0x00FD << 8 | 0x7F ; payload = 1E 70 00 00 00 00 00 00
    reply payload bytes 4..7 = little-endian float32.

Operation-mode (type 1) command payload is BIG-endian u16 fields; parameter
read/write (types 17/18) payloads are LITTLE-endian. Both per manual examples.
"""
import struct
from dataclasses import dataclass

import can

from .registers import ALL_REGISTERS, FEEDBACK_FAULT_BITS

# communication types
T_GET_ID   = 0x00
T_OP       = 0x01
T_FEEDBACK = 0x02
T_ENABLE   = 0x03
T_STOP     = 0x04
T_SET_ZERO = 0x06
T_SET_ID   = 0x07
T_READ     = 0x11   # 17
T_WRITE    = 0x12   # 18
T_FAULT    = 0x15   # 21
T_SAVE     = 0x16   # 22
T_BAUD     = 0x17   # 23
T_REPORT   = 0x18   # 24
T_PROTOCOL = 0x19   # 25

_DTYPE_PACK = {"f32": "<f", "u8": "<B", "s16": "<h", "u16": "<H", "u32": "<I"}


def make_arb_id(ctype: int, data2: int, dest: int) -> int:
    return ((ctype & 0x1F) << 24) | ((data2 & 0xFFFF) << 8) | (dest & 0xFF)


def split_arb_id(arb: int):
    return (arb >> 24) & 0x1F, (arb >> 8) & 0xFFFF, arb & 0xFF


# ---------------- scaled u16 <-> float (type 1 / type 2 fields) ----------------

def f_to_u16(x: float, xmax: float) -> int:
    """Symmetric range [-xmax, +xmax] -> [0, 65535]."""
    x = max(-xmax, min(xmax, x))
    return int(round((x + xmax) / (2.0 * xmax) * 65535.0))


def u16_to_f(u: int, xmax: float) -> float:
    return u / 65535.0 * 2.0 * xmax - xmax


def gain_to_u16(g: float, gmax: float) -> int:
    """Kp/Kd map [0, gmax] -> [0, 65535]."""
    g = max(0.0, min(gmax, g))
    return int(round(g / gmax * 65535.0))


# ---------------- frames ----------------

def msg(arb: int, data: bytes) -> can.Message:
    return can.Message(arbitration_id=arb, data=bytes(data), is_extended_id=True)


def frame_enable(motor_id: int, host_id: int) -> can.Message:
    return msg(make_arb_id(T_ENABLE, host_id, motor_id), bytes(8))


def frame_stop(motor_id: int, host_id: int, clear_fault: bool = False) -> can.Message:
    d = bytearray(8)
    if clear_fault:
        d[0] = 1
    return msg(make_arb_id(T_STOP, host_id, motor_id), d)


def frame_set_zero(motor_id: int, host_id: int) -> can.Message:
    d = bytearray(8)
    d[0] = 1
    return msg(make_arb_id(T_SET_ZERO, host_id, motor_id), d)


def frame_save(motor_id: int, host_id: int) -> can.Message:
    return msg(make_arb_id(T_SAVE, host_id, motor_id),
               bytes([1, 2, 3, 4, 5, 6, 7, 8]))


def frame_report(motor_id: int, host_id: int, enable: bool) -> can.Message:
    d = bytearray([1, 2, 3, 4, 5, 6, 1 if enable else 0, 0])
    return msg(make_arb_id(T_REPORT, host_id, motor_id), d)


def frame_op(motor_id: int, sc, pos: float, vel: float, kp: float, kd: float,
             tau_ff: float) -> can.Message:
    """Operation-control-mode (MIT) command. sc = model Scaling."""
    arb = make_arb_id(T_OP, f_to_u16(tau_ff, sc.t_max), motor_id)
    d = struct.pack(">HHHH",
                    f_to_u16(pos, sc.p_max),
                    f_to_u16(vel, sc.v_max),
                    gain_to_u16(kp, sc.kp_max),
                    gain_to_u16(kd, sc.kd_max))
    return msg(arb, d)


def frame_read(motor_id: int, host_id: int, name: str) -> can.Message:
    index, _, _, _ = ALL_REGISTERS[name]
    d = struct.pack("<H", index) + bytes(6)
    return msg(make_arb_id(T_READ, host_id, motor_id), d)


def frame_write(motor_id: int, host_id: int, name: str, value) -> can.Message:
    index, dtype, writable, _ = ALL_REGISTERS[name]
    if not writable:
        raise ValueError(f"register {name} is read-only")
    raw = struct.pack(_DTYPE_PACK[dtype], value)
    d = struct.pack("<H", index) + b"\x00\x00" + raw.ljust(4, b"\x00")
    return msg(make_arb_id(T_WRITE, host_id, motor_id), d)


# ---------------- decode ----------------

@dataclass
class Feedback:
    motor_id: int
    mode: int          # 0 reset / 1 cali / 2 run
    fault_bits: int
    pos: float         # rad (load side)
    vel: float         # rad/s
    tau: float         # Nm (estimate)
    temp: float        # deg C

    def faults(self):
        return [n for b, n in FEEDBACK_FAULT_BITS.items() if self.fault_bits & (1 << b)]


def decode_feedback(m: can.Message, sc) -> Feedback:
    _, d2, _host = split_arb_id(m.arbitration_id)
    motor_id = d2 & 0xFF
    fault_bits = (d2 >> 8) & 0x3F
    mode = (d2 >> 14) & 0x3
    p, v, t, temp = struct.unpack(">HHHH", bytes(m.data[:8]))
    return Feedback(motor_id, mode, fault_bits,
                    u16_to_f(p, sc.p_max), u16_to_f(v, sc.v_max),
                    u16_to_f(t, sc.t_max), temp / 10.0)


def decode_read_reply(m: can.Message):
    """Returns (index, name_or_None, value)."""
    index = struct.unpack("<H", bytes(m.data[:2]))[0]
    name, dtype = None, "f32"
    for n, (idx, dt, _w, _d) in ALL_REGISTERS.items():
        if idx == index:
            name, dtype = n, dt
            break
    raw = bytes(m.data[4:8])
    n_bytes = struct.calcsize(_DTYPE_PACK[dtype])
    value = struct.unpack(_DTYPE_PACK[dtype], raw[:n_bytes])[0]
    return index, name, value


def decode_fault_frame(m: can.Message):
    fault, warn = struct.unpack("<II", bytes(m.data[:8]))
    return fault, warn
