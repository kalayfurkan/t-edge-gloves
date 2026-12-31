"""Clean-up of models 1 to 5: one recording -> the sign as 50 points.

  1. finger volts: median over 170 ms, then 0 = open hand, 1 = fist, from the recording's own calibration
  2. rotation measured from the pose at the start, acceleration turned into the room
  3. the still hand before and after the sign is cut off
  4. 50 points, evenly in time

Saved: lin = finger values without limits, cut = limited to -0.5..2, 01 = limited to 0..1, own = each finger on its own range in this recording,
rest = finger values of the flat hand at the start, motion = rotation matrix (9) and acceleration (3).
Copied from tools/word_lab/data.py, tools/dtw_core.py and tools/model_lab.py, same numbers."""
import csv
import io
import math

import numpy as np

POINTS, MEDIAN_MS, G = 50, 170., 9.80665


def qmul(a, b):
    w1, x1, y1, z1 = np.moveaxis(np.asarray(a, float), -1, 0)
    w2, x2, y2, z2 = np.moveaxis(np.asarray(b, float), -1, 0)
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def qconj(q):
    return np.asarray(q, float) * np.array([1, -1, -1, -1.0])


def qrot(q, v):
    q = np.asarray(q, float)
    v = np.broadcast_to(np.asarray(v, float), q.shape[:-1] + (3,))
    t = 2 * np.cross(q[..., 1:], v)
    return v + q[..., :1] * t + np.cross(q[..., 1:], t)


def unit(q):
    n = math.sqrt(sum(c * c for c in q)) or 1.0
    return tuple(c / n for c in q)


def rotation_matrix(q):
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z),
                     2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)


def centred_median(x, n):
    """Median of the n readings around every reading, all columns at once."""
    if n <= 1:
        return x.copy()
    h, m = n // 2, len(x)
    out = np.empty_like(x)
    full = np.arange(h, m - n + h + 1)                             # places where the whole window fits
    if len(full):
        w = np.sort(np.lib.stride_tricks.sliding_window_view(x, n, axis=0), axis=-1)
        out[full] = w[..., h] if n % 2 else .5 * (w[..., h - 1] + w[..., h])
    for i in range(m):
        if i < h or i > m - n + h:
            w = np.sort(x[max(0, i - h):i - h + n], axis=0)
            k = len(w)
            out[i] = w[k // 2] if k % 2 else .5 * (w[k // 2 - 1] + w[k // 2])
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


def resample(x, n):
    """n points, evenly spaced; neighbouring readings are averaged into each point."""
    m = len(x)
    step = (m - 1) / (n - 1)
    w = np.maximum(0, 1 - np.abs(np.arange(n)[:, None] * step - np.arange(m)[None]) / max(1.0, step))
    w[0], w[-1] = 0, 0
    w[0, 0] = w[-1, -1] = 1
    return (w / w.sum(1, keepdims=True)) @ x


def clean(text, v_open, v_closed):
    """text: the recording's .csv. v_open, v_closed: its own calibration, volts of the open hand and the fist. -> {name: array}"""
    rows = list(csv.DictReader(io.StringIO(text)))
    if len(rows) < 10:
        raise ValueError(f"only {len(rows)} readings")
    t0 = float(rows[0]["t_ms"])
    t = [(float(r["t_ms"]) - t0) / 1000.0 for r in rows]
    volts = np.array([[float(r[f"v{i}"]) for i in range(5)] for r in rows])
    acc = np.array([[float(r[k]) for k in ("ax", "ay", "az")] for r in rows]) / G
    q = np.array([unit([float(r[k]) for k in ("qw", "qx", "qy", "qz")]) for r in rows])
    vo, vc = np.array([float(x) for x in v_open]), np.array([float(x) for x in v_closed])
    n = len(t)
    rate = (n - 1) / t[-1]

    # rotation since the start pose, acceleration in the room
    k0 = max(3, min(n // 4, round(.1 * rate)))                                # the still hand at the start
    f = qrot(q[:k0], [1., 0, 0]).sum(0)
    psi = math.atan2(f[1], f[0])
    qa = qmul([math.cos(-psi / 2), 0, 0, math.sin(-psi / 2)], q)              # start heading removed
    r = qa[:k0] * np.sign(qa[:k0] @ qa[0])[:, None]
    r = r.mean(0) / np.linalg.norm(r.mean(0))
    rot, room = qmul(qa, qconj(r)), qrot(qa, acc)
    for i in range(1, n):
        if rot[i] @ rot[i - 1] < 0:
            rot[i] *= -1
    down = qrot(qconj(q), [0, 0, -1.])                                         # gravity seen from the hand

    # fingers, and where the sign begins and ends
    v = centred_median(volts, max(1, round(MEDIAN_MS / 1000 * rate)))
    s, e = trim_range(np.clip((vo - v) / (vo - vc), -.5, 2.).tolist(), down.tolist(), acc.tolist(), rate)
    still = max(6, min(s, int(.35 * rate)))
    u = (vo - v) / (vo - vc)
    q = resample(rot[s:e], POINTS)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return {"lin": resample(u[s:e], POINTS),
            "cut": resample(np.clip(u, -.5, 2)[s:e], POINTS),
            "01": resample(np.clip(u, 0, 1)[s:e], POINTS),
            "own": resample(((v.max(0) - v) / (np.ptp(v, 0) + .03))[s:e], POINTS),
            "rest": np.median(u[:still], 0),
            "motion": np.hstack([rotation_matrix(q) / math.sqrt(8), resample(room[s:e], POINTS) / math.sqrt(3)])}
