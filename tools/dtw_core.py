"""DTW sign recognition core: features, resampling, banded multivariate DTW, 1-NN classifier.

Pure Python (stdlib only) so it runs on every machine in the project, and so it maps line for line onto the
C++ recognizer planned for the glove's ESP32 (Desktop\\DTW\\dtw.cpp: same resampling, band and cost shape).

Pipeline per take (one recording of one sign)
  1. Flex: 170 ms centred median of the raw volts v0..v4 (the flex_diag window), then calibrated with the
     take's own open/fist volts: u = (v_open - v) / (v_open - v_closed). u is NOT clipped to [0, 1]: signs
     often bend further than the calibration fist (u up to ~1.5); it is only bounded to [-0.5, 2].
     Middle+ring: `fingers` picks five sensors, or one middle+ring finger (avg / ring / mid).
  2. Tilt: gravity direction in the sensor frame, from the quaternion. Independent of where the body faces.
  3. Orientation: the quaternion with the take's starting heading removed (every take starts in the same rest
     pose, palm down, fingers forward), so yaw is compared relative to the start, not to magnetic north.
  4. Acceleration: BNO055 linear acceleration, sensor frame, in g.
  5. Trim: the still hand before the sign starts and after it ends is cut off (with 0.1 s margin). A change
     needs two fingers, the tilt or the acceleration, so one glitching sensor cannot start a sign.
  6. Resample to `frames` frames (triangular low-pass when shrinking; quaternions on one hemisphere).

Distance between two takes: dependent multivariate DTW inside a Sakoe-Chiba band of +-`radius` frames.
Local cost of frames a, b (each term is roughly 0..1; weights are normalised to sum 1; defaults 1, 0, 1, 0.5
picked by leave-one-out on the first 20 takes, `dtw_sign.py search`):
    w_flex   * mean_k (u_a - u_b)^2
    w_tilt   * |g_a - g_b|^2 / 4
    w_orient * (1 - dot(q_a, q_b)^2)          (q and -q are the same rotation)
    w_acc    * mean_k (acc_a - acc_b)^2       (acc in g)
Score = accumulated cost / frames. Classification: nearest template per word; margin = runner-up / best.
"""
import csv
import json
import math
import pathlib
import re
from dataclasses import dataclass, field, replace

G = 9.80665
INF = float("inf")
FINGER_SETS = ("five", "avg", "ring", "mid")
ORIENT_MODES = ("aligned", "raw")


@dataclass(frozen=True)
class Config:
    frames: int = 100           # resampled length
    radius: int = 15            # Sakoe-Chiba band half-width, frames
    fingers: str = "five"       # five (each finger separately) | avg | ring | mid (one middle+ring finger)
    orient: str = "aligned"     # aligned (start heading removed) | raw
    trim: bool = True           # cut still hand before / after the sign
    median_ms: float = 170.0    # flex median window
    clip01: bool = False        # clip u to [0, 1] like the prework (default: keep up to 2)
    w_flex: float = 1.0
    w_tilt: float = 0.0         # tilt is already inside the aligned orientation; LOO on 20 takes was best without it
    w_orient: float = 1.0
    w_acc: float = 0.5

    def feature_key(self):      # fields that change the per-take features (weights and radius do not)
        return (self.frames, self.fingers, self.orient, self.trim, self.median_ms, self.clip01)

    def describe(self):
        return (f"frames={self.frames} radius={self.radius} fingers={self.fingers} orient={self.orient} "
                f"trim={'on' if self.trim else 'off'}{' clip01' if self.clip01 else ''} w(flex,tilt,orient,acc)="
                f"{self.w_flex:g},{self.w_tilt:g},{self.w_orient:g},{self.w_acc:g}")


# ------------------------------------------------------------------------------------------- quaternions
def qmul(a, b):
    return (a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3], a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
            a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1], a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0])


def qrot(q, v):
    w, x, y, z = q
    tx, ty, tz = 2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])
    return (v[0] + w * tx + (y * tz - z * ty), v[1] + w * ty + (z * tx - x * tz), v[2] + w * tz + (x * ty - y * tx))


def qnorm(q):
    n = math.sqrt(sum(c * c for c in q)) or 1.0
    return tuple(c / n for c in q)


# ------------------------------------------------------------------------------------------------ takes
@dataclass
class Take:
    word: str
    name: str                   # file stem
    person: str
    path: str
    t: list                     # seconds from the first frame
    v: list                     # [frame][5] raw volts, thumb..pinky
    acc: list                   # [frame][3] m/s^2, sensor frame
    q: list                     # [frame][4] unit quaternion w,x,y,z
    v_open: list
    v_closed: list
    meta: dict = field(default_factory=dict)
    feats: dict = field(default_factory=dict, repr=False)   # cache: Config.feature_key() -> features

    @property
    def session(self):          # takes calibrated together share their calibration
        return tuple(round(x, 4) for x in self.v_open)

    @property
    def stamp(self):
        m = re.search(r"(\d{8}_\d{6})$", self.name)
        return m.group(1) if m else self.name


def parse_rows(rows, meta, word="", name="", path=""):
    """rows: dicts with t_ms, v0..v4, ax..az, qw..qz (sign_recorder CSV columns)."""
    if len(rows) < 10:
        raise ValueError(f"{name or path}: only {len(rows)} frames")
    t0 = float(rows[0]["t_ms"])
    v_open, v_closed = meta.get("v_open"), meta.get("v_closed")
    if not v_open or not v_closed:
        raise ValueError(f"{name or path}: no v_open / v_closed calibration in the .json")
    stem_rest = name[len(word) + 1:] if word and name.startswith(word + "_") else name
    person = re.sub(r"_?\d{8}_\d{6}$", "", stem_rest)
    return Take(word=word, name=name, person=person, path=path,
                t=[(float(r["t_ms"]) - t0) / 1000.0 for r in rows],
                v=[[float(r[f"v{i}"]) for i in range(5)] for r in rows],
                acc=[[float(r[k]) for k in ("ax", "ay", "az")] for r in rows],
                q=[qnorm([float(r[k]) for k in ("qw", "qx", "qy", "qz")]) for r in rows],
                v_open=[float(x) for x in v_open], v_closed=[float(x) for x in v_closed], meta=meta)


def load_take(csv_path, word=None):
    p = pathlib.Path(csv_path).resolve()
    meta = json.loads(p.with_suffix(".json").read_text(encoding="utf-8")) if p.with_suffix(".json").exists() else {}
    word = word or meta.get("word") or p.parent.name
    with p.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return parse_rows(rows, meta, word=word, name=p.stem, path=str(p))


def load_recordings(root):
    """All takes under <root>/<word>/*.csv, sorted by word then time."""
    takes = []
    for d in sorted(pathlib.Path(root).iterdir()):
        if d.is_dir():
            for f in sorted(d.glob("*.csv")):
                takes.append(load_take(f, word=d.name))
    takes.sort(key=lambda tk: (tk.word, tk.stamp))
    return takes


# --------------------------------------------------------------------------------------------- features
def centred_median(xs, n):
    if n <= 1:
        return list(xs)
    h, out = n // 2, []
    for i in range(len(xs)):
        w = sorted(xs[max(0, i - h):i - h + n])
        m = len(w)
        out.append(w[m // 2] if m % 2 else 0.5 * (w[m // 2 - 1] + w[m // 2]))
    return out


def _finger_values(u, fingers):
    if fingers == "five":
        return list(u)
    mr = {"avg": 0.5 * (u[2] + u[3]), "ring": u[3], "mid": u[2]}[fingers]
    return [u[0], u[1], mr, u[4]]


def _trim_range(us, gs, acc, rate):
    """[start, end) without the still hand at both ends. us: [frame][fingers], gs: [frame][3]."""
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


def _resample(frames, n_out, q_slice):
    """Triangular low-pass resampling (port of dtw::prepare). frames: list of lists. q_slice: quaternion part."""
    n = len(frames)
    qa, qb = q_slice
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
    for f in out:                                               # re-normalise quaternion part
        nq = math.sqrt(sum(f[k] * f[k] for k in range(qa, qb))) or 1.0
        for k in range(qa, qb):
            f[k] /= nq
    return out


def features(take, cfg):
    """Resampled feature frames: [u (4 or 5), g (3), q (4), acc (3)] per frame. Cached per take."""
    key = cfg.feature_key()
    if key in take.feats:
        return take.feats[key]
    n = len(take.t)
    rate = (n - 1) / (take.t[-1] or 1.0)
    nmed = max(1, round(cfg.median_ms / 1000.0 * rate))
    med = [centred_median([take.v[k][i] for k in range(n)], nmed) for i in range(5)]
    span = [(o - c) if abs(o - c) > 1e-3 else 1e-3 for o, c in zip(take.v_open, take.v_closed)]
    lo, hi = (0.0, 1.0) if cfg.clip01 else (-0.5, 2.0)
    u5 = [[max(lo, min(hi, (take.v_open[i] - med[i][k]) / span[i])) for i in range(5)] for k in range(n)]
    us = [_finger_values(u, cfg.fingers) for u in u5]
    gs = [qrot((q[0], -q[1], -q[2], -q[3]), (0.0, 0.0, -1.0)) for q in take.q]
    acc = [[a / G for a in av] for av in take.acc]
    if cfg.orient == "aligned":
        k0 = max(3, min(n // 4, round(0.1 * rate)))
        fx = [sum(qrot(take.q[k], (1.0, 0.0, 0.0))[c] for k in range(k0)) for c in range(2)]
        psi = math.atan2(fx[1], fx[0])                          # heading of the fingers at the start
        h = (math.cos(-psi / 2), 0.0, 0.0, math.sin(-psi / 2))
        qs = [qmul(h, q) for q in take.q]
    else:
        qs = list(take.q)
    start, end = _trim_range(us, gs, acc, rate) if cfg.trim else (0, n)
    nf = len(us[0])
    frames = [us[k] + list(gs[k]) + list(qs[k]) + acc[k] for k in range(start, end)]
    out = _resample(frames, cfg.frames, (nf + 3, nf + 7))
    for f in out:                                               # gravity back to unit length
        ng = math.sqrt(f[nf] ** 2 + f[nf + 1] ** 2 + f[nf + 2] ** 2) or 1.0
        f[nf], f[nf + 1], f[nf + 2] = f[nf] / ng, f[nf + 1] / ng, f[nf + 2] / ng
    feats = {"frames": [tuple(f) for f in out], "nf": nf, "trim": (start, end, n),
             "trim_s": (take.t[start], take.t[end - 1])}
    take.feats[key] = feats
    return feats


# -------------------------------------------------------------------------------------------------- DTW
def pair_groups(fa, fb, radius):
    """Per band cell (row-major), the four unweighted cost terms. Lets weights change without recomputing."""
    A, B, nf = fa["frames"], fb["frames"], fa["nf"]
    if fb["nf"] != nf:
        raise ValueError("feature sets differ")
    N = len(A)
    gf, gt, go, ga = [], [], [], []
    for i in range(N):
        a = A[i]
        for j in range(max(0, i - radius), min(N, i + radius + 1)):
            b = B[j]
            gf.append(sum((a[k] - b[k]) ** 2 for k in range(nf)) / nf)
            gt.append(((a[nf] - b[nf]) ** 2 + (a[nf + 1] - b[nf + 1]) ** 2 + (a[nf + 2] - b[nf + 2]) ** 2) / 4.0)
            d = a[nf + 3] * b[nf + 3] + a[nf + 4] * b[nf + 4] + a[nf + 5] * b[nf + 5] + a[nf + 6] * b[nf + 6]
            go.append(1.0 - min(1.0, d * d))
            ga.append(((a[nf + 7] - b[nf + 7]) ** 2 + (a[nf + 8] - b[nf + 8]) ** 2 + (a[nf + 9] - b[nf + 9]) ** 2) / 3.0)
    return (gf, gt, go, ga), N


def dtw_from_groups(groups, N, radius, cfg):
    s = cfg.w_flex + cfg.w_tilt + cfg.w_orient + cfg.w_acc
    wf, wt, wo, wa = cfg.w_flex / s, cfg.w_tilt / s, cfg.w_orient / s, cfg.w_acc / s
    gf, gt, go, ga = groups
    prev = [INF] * (N + 1)
    prev[0] = 0.0
    idx = 0
    for i in range(1, N + 1):
        cur = [INF] * (N + 1)
        lo, hi = max(1, i - radius), min(N, i + radius)
        for j in range(lo, hi + 1):
            c = wf * gf[idx] + wt * gt[idx] + wo * go[idx] + wa * ga[idx]
            idx += 1
            p = prev[j - 1]
            if prev[j] < p:
                p = prev[j]
            if cur[j - 1] < p:
                p = cur[j - 1]
            cur[j] = c + p
        prev = cur
    return prev[N] / N


def distance(take_a, take_b, cfg):
    fa, fb = features(take_a, cfg), features(take_b, cfg)
    groups, N = pair_groups(fa, fb, cfg.radius)
    return dtw_from_groups(groups, N, cfg.radius, cfg)


def rank_words(scores):
    """scores: list of (template_take, score). -> [(word, best score, template name)] best first."""
    best = {}
    for tk, s in scores:
        if tk.word not in best or s < best[tk.word][0]:
            best[tk.word] = (s, tk.name)
    return sorted(((w, s, n) for w, (s, n) in best.items()), key=lambda x: x[1])


def classify(query, templates, cfg):
    """-> ranked [(word, score, template)], margin (runner-up / best; inf if only one word)."""
    ranked = rank_words([(tk, distance(query, tk, cfg)) for tk in templates if tk.path != query.path])
    margin = ranked[1][1] / ranked[0][1] if len(ranked) > 1 and ranked[0][1] > 0 else INF
    return ranked, margin


def with_(cfg, **kw):
    return replace(cfg, **kw)
