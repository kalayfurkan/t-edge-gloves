"""Clean-up of models 8 and 9 (Astra): one recording -> 32 steps x 14 values.

  1. finger volts: median over 170 ms, measured from the flat hand at the start and divided by the open-to-fist range of the recording's own
     calibration, large bends pressed together (2 tanh(x/2))
  2. rotation since the start pose (6 values of the rotation matrix), acceleration in the frame of the start pose, divided by 4
  3. the still hand is cut off, the last step is always the end of the recording
Saved: x [448], single precision. Copied from astra_work/tools/phase1/signals.py and astra_work/tools/phase3/runtime.py, same numbers."""
import csv
import io
import math
from bisect import bisect_left, bisect_right
from functools import lru_cache
from statistics import median

import numpy as np

LENGTH = 32


def unit(q):
    n = math.hypot(*q)
    if n < 1e-8:
        raise ValueError("Invalid quaternion")
    return tuple(x / n for x in q)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def relative(a, b):
    """Hamilton product conjugate(a) * b, sensor to initial sensor frame."""
    w, x, y, z = a
    s, i, j, k = b
    return (w*s + x*i + y*j + z*k, w*i - x*s - y*k + z*j,
            w*j + x*k - y*s - z*i, w*k - x*j + y*i - z*s)


def columns(q):
    w, x, y, z = q
    return ((1 - 2*(y*y + z*z), 2*(x*y + w*z), 2*(x*z - w*y)),
            (2*(x*y - w*z), 1 - 2*(x*x + z*z), 2*(y*z + w*x)),
            (2*(x*z + w*y), 2*(y*z - w*x), 1 - 2*(x*x + y*y)))


def active_bounds(t, q, acc):
    # Require 40 ms of departure. Repeated 50 Hz readings are not independent.
    limit = math.cos(math.radians(3) / 2)
    def departure(indices, anchor):
        start = None
        for i in indices:
            if abs(dot(q[i], q[anchor])) < limit or math.dist(acc[i], acc[anchor]) > .75:
                if start is None:
                    start = i
                if abs(t[i] - t[start]) >= 40:
                    return t[start]
            else:
                start = None
        return None
    onset = departure(range(len(t)), 0)
    last = departure(reversed(range(len(t))), -1)
    lo = max(0, onset - 48) if onset is not None else 0
    hi = min(t[-1], last + 120) if last is not None else t[-1]
    if hi - lo < 240:
        lo, hi = 0, t[-1]
    return lo, hi, onset


def encode(t, volts, quat, acc_, opened, closed):
    q = []
    for raw in quat:
        u = unit(raw)
        if q and dot(q[-1], u) < 0:
            u = tuple(-x for x in u)
        q.append(u)
    span = [max(.05, x-y) for x, y in zip(opened, closed)]
    lo, hi, onset = active_bounds(t, q, acc_)
    n = max(1, bisect_left(t, min(160, onset if onset is not None else 160)))
    ref = unit([sum(a) for a in zip(*q[:n])])
    rest = [median(a) for a in zip(*volts[:n])]
    bad_start = (t[n-1] < 64 or
                 median((x-y)/d for x, y, d in zip(opened, rest, span)) >= .75)
    origin = opened if bad_start else rest
    bias = (0., 0., 0.) if bad_start else tuple(median(a) for a in zip(*acc_[:n]))
    # Match the recorder's centered 170 ms median, including truncated edge windows.
    width = int(.5 + 170 * (len(t)-1) / t[-1])

    @lru_cache(maxsize=8)
    def filtered(i):
        start = i - width//2
        v = tuple(median(a) for a in zip(*volts[max(0, start):start+width]))
        acc = tuple(sum(a)/len(a) for a in zip(*acc_[max(0, i-2):i+3]))
        return v, acc

    frames = []
    for k in range(LENGTH):
        # Keep the actual final handshape even when the stationary tail is long.
        at = lo + (hi-lo) * k/(LENGTH-1) if k < LENGTH-1 else t[-1]
        i = min(len(t)-2, bisect_right(t, at)-1)
        u = (at - t[i]) / (t[i+1]-t[i])
        def lerp(a, b):
            return tuple(x + u*(y-x) for x, y in zip(a, b))
        v0, a0 = filtered(i)
        v1, a1 = filtered(i+1)
        bend = [(x-y)/d for x, y, d in zip(origin, lerp(v0, v1), span)]
        bend = [2 * math.tanh(x/2) for x in bend]
        rot = columns(relative(ref, unit(lerp(q[i], q[i+1]))))
        orientation = [x-y for x, y in zip(rot[0]+rot[1], (1, 0, 0, 0, 1, 0))]
        a = lerp(a0, a1)
        aligned = [(dot(row, a) - b)/4 for row, b in zip(zip(*rot), bias)]
        frames.append(bend + orientation + aligned)
    return [x for frame in frames for x in frame]


def clean(text, v_open, v_closed):
    """text: the recording's .csv. v_open, v_closed: its own calibration, volts of the open hand and the fist. -> {name: array}"""
    rows = list(csv.DictReader(io.StringIO(text)))
    times = [int(r["t_ms"]) for r in rows]
    if len(rows) < 2 or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("the time does not always go forward")
    def numbers(xs):
        values = tuple(map(float, xs))
        if not all(math.isfinite(x) for x in values):
            raise ValueError("a reading is not a number")
        return values
    def series(names):
        return [numbers(r[k] for k in names) for r in rows]
    opened, closed = numbers(v_open), numbers(v_closed)
    if len(opened) != 5 or len(closed) != 5:
        raise ValueError("the calibration does not have five fingers")
    q = series(("qw", "qx", "qy", "qz"))
    if any(math.hypot(*x) < 1e-8 for x in q):
        raise ValueError("the orientation sensor gave no direction")
    x = encode([t-times[0] for t in times], series([f"v{i}" for i in range(5)]), q, series(("ax", "ay", "az")), opened, closed)
    return {"x": np.array(x, np.float32)}
