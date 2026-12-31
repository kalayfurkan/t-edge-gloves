"""Clean-up of model 6, the recorder's first DTW: one recording -> the sign as 100 points with 12 values each.

  fingers (5)       median over 170 ms, 0 = open hand, 1 = fist from the recording's own calibration, limited to -0.5..2
  orientation (4)   quaternion, the direction at the start taken out
  acceleration (3)  in g, as the sensor sees it
The still hand before and after the sign is cut off. Saved: x [100, 12].
Copied from tools/dtw_core.py, same numbers."""
import csv
import io
import math

import numpy as np

FRAMES, MEDIAN_MS, G = 100, 170., 9.80665


def qmul(a, b):
    return (a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3], a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
            a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1], a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0])


def qrot(q, v):
    w, x, y, z = q
    tx, ty, tz = 2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])
    return (v[0] + w * tx + (y * tz - z * ty), v[1] + w * ty + (z * tx - x * tz), v[2] + w * tz + (x * ty - y * tx))


def unit(q):
    n = math.sqrt(sum(c * c for c in q)) or 1.0
    return tuple(c / n for c in q)


def centred_median(xs, n):
    if n <= 1:
        return list(xs)
    h, out = n // 2, []
    for i in range(len(xs)):
        w = sorted(xs[max(0, i - h):i - h + n])
        m = len(w)
        out.append(w[m // 2] if m % 2 else 0.5 * (w[m // 2 - 1] + w[m // 2]))
    return out


def trim_range(us, gs, acc, rate):
    """[start, end) without the still hand at both ends. us: [reading][fingers], gs: gravity [reading][3], acc in g."""
    n = len(us)
    k0 = max(3, min(n // 4, round(0.1 * rate)))
    margin = round(0.1 * rate)
    TH_U, TH_G, TH_A = 0.15, 0.10, 1.5 / G

    def ref(idx):
        return ([sum(us[i][f] for i in idx) / len(idx) for f in range(len(us[0]))],
                [sum(gs[i][c] for i in idx) / len(idx) for c in range(3)])

    def active(i, ru, rg):
        du = sorted((abs(us[i][f] - ru[f]) for f in range(len(ru))), reverse=True)
        dg = math.sqrt(sum((gs[i][c] - rg[c]) ** 2 for c in range(3)))
        da = math.sqrt(sum(a * a for a in acc[i]))
        return du[1] > TH_U or dg > TH_G or da > TH_A          # du[1]: second-largest finger change

    ru, rg = ref(range(k0))
    start = next((i for i in range(n) if active(i, ru, rg)), 0)
    ru, rg = ref(range(n - k0, n))
    end = next((i for i in range(n - 1, -1, -1) if active(i, ru, rg)), n - 1)
    start, end = max(0, start - margin), min(n, end + margin + 1)
    if end - start < max(10, n // 5):                           # nothing clear: keep everything
        return 0, n
    return start, end


def resample(frames, n_out, qa, qb):
    """n_out points; neighbouring readings are averaged into each point. Columns qa to qb are the quaternion."""
    n = len(frames)
    out = []
    step = (n - 1) / (n_out - 1)
    support = max(1.0, step)
    for j in range(n_out):
        if j == 0 or j == n_out - 1:
            out.append(list(frames[0 if j == 0 else n - 1]))
            continue
        pos = j * step
        first, last = max(0, math.ceil(pos - support)), min(n - 1, math.floor(pos + support))
        ref = frames[int(pos + 0.5)]
        acc_v, total = [0.0] * len(ref), 0.0
        for i in range(first, last + 1):
            w = max(0.0, 1.0 - abs(pos - i) / support)
            if w == 0:
                continue
            s = frames[i]
            sign = -1.0 if sum(ref[k] * s[k] for k in range(qa, qb)) < 0 else 1.0
            for k in range(len(s)):
                acc_v[k] += w * (s[k] * sign if qa <= k < qb else s[k])
            total += w
        out.append([x / total for x in acc_v])
    for f in out:                                               # quaternion back to length 1
        nq = math.sqrt(sum(f[k] * f[k] for k in range(qa, qb))) or 1.0
        for k in range(qa, qb):
            f[k] /= nq
    return out


def clean(text, v_open, v_closed):
    """text: the recording's .csv. v_open, v_closed: its own calibration, volts of the open hand and the fist. -> {name: array}"""
    rows = list(csv.DictReader(io.StringIO(text)))
    if len(rows) < 10:
        raise ValueError(f"only {len(rows)} readings")
    t0, n = float(rows[0]["t_ms"]), len(rows)
    t = [(float(r["t_ms"]) - t0) / 1000.0 for r in rows]
    volts = [[float(r[f"v{i}"]) for i in range(5)] for r in rows]
    acc = [[float(r[k]) / G for k in ("ax", "ay", "az")] for r in rows]
    quat = [unit([float(r[k]) for k in ("qw", "qx", "qy", "qz")]) for r in rows]
    v_open, v_closed = [float(x) for x in v_open], [float(x) for x in v_closed]
    rate = (n - 1) / (t[-1] or 1.0)

    nmed = max(1, round(MEDIAN_MS / 1000.0 * rate))
    med = [centred_median([volts[k][i] for k in range(n)], nmed) for i in range(5)]
    span = [(o - c) if abs(o - c) > 1e-3 else 1e-3 for o, c in zip(v_open, v_closed)]
    us = [[max(-0.5, min(2.0, (v_open[i] - med[i][k]) / span[i])) for i in range(5)] for k in range(n)]
    gs = [qrot((q[0], -q[1], -q[2], -q[3]), (0.0, 0.0, -1.0)) for q in quat]
    k0 = max(3, min(n // 4, round(0.1 * rate)))
    fx = [sum(qrot(quat[k], (1.0, 0.0, 0.0))[c] for k in range(k0)) for c in range(2)]
    psi = math.atan2(fx[1], fx[0])                              # where the fingers point at the start
    h = (math.cos(-psi / 2), 0.0, 0.0, math.sin(-psi / 2))
    qs = [qmul(h, q) for q in quat]
    start, end = trim_range(us, gs, acc, rate)
    return {"x": np.array(resample([us[k] + list(qs[k]) + acc[k] for k in range(start, end)], FRAMES, 5, 9))}
