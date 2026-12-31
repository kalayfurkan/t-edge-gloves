"""Per-take processing. No labels, signer IDs or statistics from other takes."""

import csv
import io
import json
import math
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from functools import lru_cache
from statistics import median

from protocols import checked_bytes

LENGTH = 32
CHANNELS = 14


@dataclass
class Signal:
    t: list
    volts: list
    q: list
    acc: list
    opened: list
    closed: list


def load_signal(take):
    meta = json.loads(checked_bytes(take, "json"))
    if (meta["who"], meta["cal_time"], meta["word"]) != (*take.group, take.word):
        raise ValueError(f"Metadata mismatch in {take.take}")
    rows = list(csv.DictReader(io.StringIO(checked_bytes(take, "csv").decode("utf-8-sig"))))
    def series(names):
        return [tuple(float(r[n]) for n in names) for r in rows]
    t = [int(r["t_ms"]) - int(rows[0]["t_ms"]) for r in rows]
    return Signal(t, series([f"v{i}" for i in range(5)]), series(("qw", "qx", "qy", "qz")),
                  series(("ax", "ay", "az")), meta["v_open"], meta["v_closed"])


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


def yaw_reference(q):
    """World-Z rotation taking horizontal X to the projected sensor X heading."""
    x, y, _ = columns(q)
    if math.hypot(x[0], x[1]) > .1:
        angle = math.atan2(x[1], x[0])
    else:
        angle = math.atan2(-y[0], y[1])
    return math.cos(angle/2), 0., 0., math.sin(angle/2)


def finger_departures(volts, spans, anchor, i):
    # Compare 7-frame medians to the first/last 7 frames. Keep a small
    # absolute deadband for fingers with a very small calibration span.
    delta = sorted(abs(median(a)-v) / max(.08, d)
                   for a, v, d in zip(zip(*volts[max(0, i-3):i+4]), anchor, spans))
    return delta[-1] > .35 or delta[-2] > .20


def active_bounds(t, q, acc, volts=None, spans=None):
    # Require 40 ms of departure. Repeated 50 Hz readings are not independent.
    limit = math.cos(math.radians(3) / 2)
    def departure(indices, anchor):
        start = None
        if volts is not None:
            edge = volts[:7] if anchor == 0 else volts[-7:]
            v0 = tuple(median(a) for a in zip(*edge))
        for i in indices:
            if (abs(dot(q[i], q[anchor])) < limit or math.dist(acc[i], acc[anchor]) > .75
                    or (volts is not None and finger_departures(volts, spans, v0, i))):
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


def encode(s, baseline="rest", trim=True, velocity=False, *,
           yaw_only=False, finger_trim=False, soft=False):
    t = s.t
    q = []
    for raw in s.q:
        u = unit(raw)
        if q and dot(q[-1], u) < 0:
            u = tuple(-x for x in u)
        q.append(u)
    span = [max(.05, x-y) for x, y in zip(s.opened, s.closed)]
    lo, hi, onset = active_bounds(t, q, s.acc, s.volts if finger_trim else None, span)
    if not trim:
        lo, hi = 0, t[-1]
    n = max(1, bisect_left(t, min(160, onset if onset is not None else 160)))
    ref = unit([sum(a) for a in zip(*q[:n])])
    rest = [median(a) for a in zip(*s.volts[:n])]
    bad_start = (t[n-1] < 64 or
                 median((x-y)/d for x, y, d in zip(s.opened, rest, span)) >= .75)
    origin = s.opened if bad_start or baseline == "open" else rest
    scale = [.1*x for x in origin] if baseline == "fraction" else span
    bias = (0., 0., 0.) if bad_start else tuple(median(a) for a in zip(*s.acc[:n]))
    if yaw_only:
        heading = yaw_reference(ref)
        # The stationary bias is in sensor coordinates. Express it in the
        # same gravity-aligned frame as each rotated acceleration sample.
        bias = tuple(dot(row, bias) for row in zip(*columns(relative(heading, ref))))
        ref = heading
    # Match the recorder's centered 170 ms median, including truncated edge windows.
    width = int(.5 + 170 * (len(t)-1) / t[-1])

    @lru_cache(maxsize=8)
    def filtered(i):
        start = i - width//2
        v = tuple(median(a) for a in zip(*s.volts[max(0, start):start+width]))
        acc = tuple(sum(a)/len(a) for a in zip(*s.acc[max(0, i-2):i+3]))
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
        bend = [(x-y)/d for x, y, d in zip(origin, lerp(v0, v1), scale)]
        if soft:
            bend = [2 * math.tanh(x/2) for x in bend]
        rot = columns(relative(ref, unit(lerp(q[i], q[i+1]))))
        orientation = [x-y for x, y in zip(rot[0]+rot[1], (1, 0, 0, 0, 1, 0))]
        a = lerp(a0, a1)
        aligned = [(dot(row, a) - b)/4 for row, b in zip(zip(*rot), bias)]
        frames.append(bend + orientation + aligned)
    if velocity:
        # Central differences per resampled time step, with one-sided endpoints.
        result = []
        for i, x in enumerate(frames):
            a, b = max(0, i-1), min(LENGTH-1, i+1)
            result.append(x + [(v-u)/(b-a) for u, v in zip(frames[a], frames[b])])
        frames = result
    return [x for frame in frames for x in frame], (lo, hi, n, bad_start)
