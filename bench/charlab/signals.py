"""Test excitation signals. Every generator is a function of time t [s]
returning the command value; parameters come from the test YAML so a run is
fully reproducible from its config snapshot."""
import numpy as np


def step_train(amplitudes, dwell, repeats, center=0.0):
    """Sequence of (value, duration): center -> +a -> center -> -a -> ... """
    seq = []
    for a in amplitudes:
        for _ in range(repeats):
            seq += [(center + a, dwell), (center, dwell),
                    (center - a, dwell), (center, dwell)]
    return piecewise(seq)


def staircase(levels, dwell, bipolar=True, return_to_zero=True):
    seq = []
    signs = [1, -1] if bipolar else [1]
    for s in signs:
        for lv in levels:
            seq.append((s * lv, dwell))
            if return_to_zero:
                seq.append((0.0, dwell * 0.5))
    return piecewise(seq)


def dwell_ladder(levels, dwell, randomize=False, seed=0):
    lv = list(levels)
    if randomize:
        rng = np.random.default_rng(seed)
        lv = list(rng.permutation(lv))
    seq = [(v, dwell) for v in lv] + [(0.0, 1.0)]
    return piecewise(seq)


def piecewise(seq):
    """seq = [(value, duration), ...] -> f(t), total_duration"""
    durs = np.array([d for _, d in seq])
    edges = np.concatenate([[0.0], np.cumsum(durs)])
    vals = np.array([v for v, _ in seq])
    total = float(edges[-1])

    def f(t):
        if t >= total:
            return float(vals[-1])
        i = int(np.searchsorted(edges, t, side="right")) - 1
        return float(vals[max(0, min(i, len(vals) - 1))])
    return f, total


def ramp(rate, limit):
    """Linear ramp from 0 at given rate, clipped at limit."""
    total = abs(limit / rate) + 1.0

    def f(t):
        return float(np.clip(rate * t, -abs(limit), abs(limit)))
    return f, total


def sine(amp, freq, cycles, offset=0.0):
    total = cycles / freq

    def f(t):
        return offset + amp * np.sin(2 * np.pi * freq * t)
    return f, total


def log_chirp(amp, f0, f1, duration, offset=0.0):
    k = np.log(f1 / f0)

    def f(t):
        t = min(t, duration)
        phase = 2 * np.pi * f0 * duration / k * (np.exp(t / duration * k) - 1.0)
        return offset + amp * np.sin(phase)
    return f, duration


def multisine(amp, freqs, duration, seed=1, offset=0.0):
    """Equal-amplitude multisine with randomized (Schroeder-ish) phases."""
    rng = np.random.default_rng(seed)
    phases = rng.uniform(0, 2 * np.pi, len(freqs))
    freqs = np.asarray(freqs, dtype=float)
    a = amp / np.sqrt(len(freqs))

    def f(t):
        return offset + float(a * np.sum(np.sin(2 * np.pi * freqs * t + phases)))
    return f, duration


def prbs(amp, clock_hz, duration, seed=2, offset=0.0):
    """Random binary sequence, held for 1/clock_hz. Seed makes it reproducible."""
    n = int(np.ceil(duration * clock_hz)) + 1
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, n) * 2 - 1

    def f(t):
        i = min(int(t * clock_hz), n - 1)
        return offset + amp * float(bits[i])
    return f, duration


def square(amp, freq, cycles, offset=0.0):
    total = cycles / freq

    def f(t):
        return offset + amp * (1.0 if (t * freq) % 1.0 < 0.5 else -1.0)
    return f, total


def triangle(amp, freq, cycles, offset=0.0):
    total = cycles / freq

    def f(t):
        ph = (t * freq) % 1.0
        v = 4 * ph - 1 if ph < 0.5 else 3 - 4 * ph
        return offset + amp * v
    return f, total


def pulses(level, width, gap, count, alternate=True):
    seq = []
    for i in range(count):
        s = -1 if (alternate and i % 2) else 1
        seq += [(s * level, width), (0.0, gap)]
    return piecewise(seq)


def constant(value, duration):
    def f(t):
        return value
    return f, duration


def build(spec: dict):
    """Build a signal from a config dict: {type: ..., <params>}."""
    kind = spec["type"]
    kw = {k: v for k, v in spec.items() if k != "type"}
    return {
        "step_train": step_train, "staircase": staircase, "dwell_ladder": dwell_ladder,
        "ramp": ramp, "sine": sine, "log_chirp": log_chirp, "multisine": multisine,
        "prbs": prbs, "square": square, "triangle": triangle, "pulses": pulses,
        "constant": constant,
    }[kind](**kw)
