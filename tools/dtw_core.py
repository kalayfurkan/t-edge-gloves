"""DTW sign recognition core: features, resampling, banded multivariate DTW, 1-NN classifier.

Pure Python (stdlib only) so it runs on every machine in the project, and so it maps line for line onto the
C++ recognizer planned for the glove's ESP32 (firmware/DTWFitCheck/dtw.cpp: same resampling, band and cost shape).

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

Templates (see "templates" below): every take can be a template, or each word keeps 1 or 2 templates, built
as the most typical real take of a group (medoid) or as a DTW average of the group (DBA).
"""
import csv
import json
import math
import pathlib
import re
import statistics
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
    person = (meta.get("who") or re.sub(r"_?\d{8}_\d{6}$", "", stem_rest)).strip()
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
    feats = {"frames": [tuple(f) for f in out], "nf": nf, "key": key, "trim": (start, end, n),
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


def _feats(x, cfg):
    """Features of a Take (computed, cached) or of a Template (stored; must match cfg)."""
    if isinstance(x, Template):
        if x.feats.get("key") != cfg.feature_key():
            raise ValueError(f"template {x.name} was built with other feature settings")
        return x.feats
    return features(x, cfg)


def distance(a, b, cfg):
    """DTW distance between two takes and/or templates."""
    groups, N = pair_groups(_feats(a, cfg), _feats(b, cfg), cfg.radius)
    return dtw_from_groups(groups, N, cfg.radius, cfg)


def rank_words(scores):
    """scores: list of (template, score); a template is a Take or a Template.
    -> [(word, best score, template name)] best first."""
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


# --------------------------------------------------------------------------------------------- templates
# Instead of comparing a new take with every recorded take, each word can keep a few templates:
#   all     every take is a template (plain 1-NN, as in `eval`)
#   medoidK the real take with the smallest total DTW distance to the rest of its group, K groups per word
#   dbaK    DTW Barycenter Averaging of each group (Petitjean et al. 2011): align every take of the group to the
#           current average with DTW, average the frames that DTW matched, repeat; starts from the group's medoid
#           (Petitjean et al. 2014/2016). With this cost each update is the exact minimiser of every term (mean for
#           flex and acceleration, normalised mean for gravity, Markley's average for 1 - dot^2), so the total DTW
#           cost to the group never goes up; it stops when it no longer goes down.
# Groups (K = 2): k-medoids on the word's DTW distances after dropping outliers. Each group needs at least
# `min_cluster` takes and the groups must be clearly apart (`split_ratio`), otherwise the word gets 1 template.
# With no more takes than K, every take is its own template (nothing to compress).

@dataclass
class Template:
    word: str
    name: str
    feats: dict                 # same layout as features()
    kind: str = "take"          # take | medoid (real recordings) | dba (an average)
    sources: tuple = ()         # names of the takes it stands for
    path: str = ""              # file of the real take (take / medoid); "" for an average


@dataclass(frozen=True)
class TemplateOpts:
    outlier: float = 2.5        # drop a take whose nearest same-word take is > outlier x the word's median such
                                # distance (needs >= 4 takes; 0 = off)
    min_cluster: int = 2        # every group needs at least this many takes
    split_ratio: float = 1.3    # 2 groups only if mean between-group distance >= ratio x mean within-group (0 = always)
    dba_iter: int = 10          # DBA rounds at most


METHODS = {"all": ("all", 0), "medoid1": ("medoid", 1), "medoid2": ("medoid", 2), "dba1": ("dba", 1), "dba2": ("dba", 2)}


class Cache:
    """Per-pair DTW cost terms of real recordings (by file path) and finished DBA averages."""

    def __init__(self):
        self.groups = {}
        self.dba = {}

    def dist(self, a, b, cfg):
        pa, pb = getattr(a, "path", ""), getattr(b, "path", "")
        if not pa or not pb:                                    # an average: nothing to reuse
            return distance(a, b, cfg)
        if pa > pb:                                             # DTW here is symmetric
            a, b, pa, pb = b, a, pb, pa
        key = (cfg.feature_key(), cfg.radius, pa, pb)
        g = self.groups.get(key)
        if g is None:
            g = self.groups[key] = pair_groups(_feats(a, cfg), _feats(b, cfg), cfg.radius)
        return dtw_from_groups(g[0], g[1], cfg.radius, cfg)


def _weights(cfg):
    s = cfg.w_flex + cfg.w_tilt + cfg.w_orient + cfg.w_acc
    return cfg.w_flex / s, cfg.w_tilt / s, cfg.w_orient / s, cfg.w_acc / s


def _cell_cost(a, b, nf, w):
    f = sum((a[k] - b[k]) ** 2 for k in range(nf)) / nf
    t = ((a[nf] - b[nf]) ** 2 + (a[nf + 1] - b[nf + 1]) ** 2 + (a[nf + 2] - b[nf + 2]) ** 2) / 4.0
    d = a[nf + 3] * b[nf + 3] + a[nf + 4] * b[nf + 4] + a[nf + 5] * b[nf + 5] + a[nf + 6] * b[nf + 6]
    o = 1.0 - min(1.0, d * d)
    g = ((a[nf + 7] - b[nf + 7]) ** 2 + (a[nf + 8] - b[nf + 8]) ** 2 + (a[nf + 9] - b[nf + 9]) ** 2) / 3.0
    return w[0] * f + w[1] * t + w[2] * o + w[3] * g


def dtw_path(fa, fb, cfg):
    """Same DTW as dtw_from_groups, plus the warping path. -> (score, [(i, j), ...]) 0-based, i in fa, j in fb."""
    A, B, nf = fa["frames"], fb["frames"], fa["nf"]
    N, R, w = len(A), cfg.radius, _weights(cfg)
    D = [[INF] * (N + 1) for _ in range(N + 1)]
    D[0][0] = 0.0
    for i in range(1, N + 1):
        a, Di, Dp = A[i - 1], D[i], D[i - 1]
        for j in range(max(1, i - R), min(N, i + R) + 1):
            p = Dp[j - 1]
            if Dp[j] < p:
                p = Dp[j]
            if Di[j - 1] < p:
                p = Di[j - 1]
            Di[j] = _cell_cost(a, B[j - 1], nf, w) + p
    i, j, path = N, N, []
    while True:
        path.append((i - 1, j - 1))
        if i == 1 and j == 1:
            break
        diag, up, left = D[i - 1][j - 1], D[i - 1][j], D[i][j - 1]
        if diag <= up and diag <= left:
            i, j = i - 1, j - 1
        elif up <= left:
            i -= 1
        else:
            j -= 1
    path.reverse()
    return D[N][N] / N, path


def quat_average(qs, ref):
    """Markley et al. 2007: unit eigenvector of sum(q q^T) with the largest eigenvalue (power iteration from ref).
    It maximises sum (q . v)^2, i.e. minimises the orientation cost sum (1 - dot^2). Sign matched to ref."""
    M = [[0.0] * 4 for _ in range(4)]
    for q in qs:
        for r in range(4):
            qr = q[r]
            Mr = M[r]
            for c in range(4):
                Mr[c] += qr * q[c]
    v = list(ref)
    for _ in range(100):
        nv = [M[r][0] * v[0] + M[r][1] * v[1] + M[r][2] * v[2] + M[r][3] * v[3] for r in range(4)]
        n = math.sqrt(sum(x * x for x in nv))
        if n == 0:
            return tuple(ref)
        nv = [x / n for x in nv]
        done = sum(abs(nv[k] - v[k]) for k in range(4)) < 1e-12
        v = nv
        if done:
            break
    if sum(v[k] * ref[k] for k in range(4)) < 0:
        v = [-x for x in v]
    return tuple(v)


def _average_frames(frames, nf, ref):
    n = len(frames)
    out = [sum(f[k] for f in frames) / n for k in range(nf)]
    g = [sum(f[nf + c] for f in frames) / n for c in range(3)]
    ng = math.sqrt(sum(x * x for x in g)) or 1.0
    out += [x / ng for x in g]
    out += list(quat_average([f[nf + 3:nf + 7] for f in frames], ref[nf + 3:nf + 7]))
    out += [sum(f[nf + 7 + c] for f in frames) / n for c in range(3)]
    return tuple(out)


def dba(members, cfg, init, max_iter=10):
    """DTW Barycenter Averaging of feature dicts `members`, starting from `init` (the group's medoid)."""
    nf = init["nf"]
    avg, best, best_cost, it = list(init["frames"]), None, INF, 0
    for it in range(max_iter + 1):
        cur = {"frames": avg, "nf": nf}
        assoc, cost = [[] for _ in avg], 0.0
        for m in members:
            sc, path = dtw_path(cur, m, cfg)
            cost += sc
            F = m["frames"]
            for i, j in path:
                assoc[i].append(F[j])
        if cost >= best_cost * (1 - 1e-6):                      # no real improvement: keep the best one
            break
        best, best_cost = avg, cost
        if it == max_iter:
            break
        avg = [_average_frames(assoc[i], nf, avg[i]) for i in range(len(avg))]
    return {"frames": [tuple(f) for f in best], "nf": nf, "key": init["key"],
            "dba_cost": best_cost / len(members), "dba_rounds": it}


def _medoid(D, members):
    return min(members, key=lambda m: (sum(D[m][x] for x in members), m))   # ties: the earlier take


def kmedoids(D, k):
    """k-medoids on a distance matrix. -> (cost, clusters [index lists], medoids). Deterministic: for k = 2 and
    up to 40 items every pair of start medoids is tried; otherwise farthest-first starts."""
    n = len(D)

    def run(meds):
        cl = None
        for _ in range(100):
            cl = [[] for _ in meds]
            for i in range(n):
                cl[min(range(len(meds)), key=lambda c: (D[i][meds[c]], c))].append(i)
            if any(not c for c in cl):
                return None
            new = [_medoid(D, c) for c in cl]
            if new == meds:
                break
            meds = new
        return sum(D[i][meds[c]] for c in range(len(cl)) for i in cl[c]), cl, meds

    if k == 2 and n <= 40:
        starts = [[a, b] for a in range(n) for b in range(a + 1, n)]
    else:
        meds = [_medoid(D, list(range(n)))]
        while len(meds) < k:
            meds.append(max((i for i in range(n) if i not in meds), key=lambda i: (min(D[i][m] for m in meds), -i)))
        starts = [meds]
    best = None
    for s0 in starts:
        r = run(s0)
        if r and (best is None or r[0] < best[0] - 1e-12):
            best = r
    return best


def drop_outliers(D, factor):
    """-> (kept indices, dropped indices). A take is dropped when its nearest same-word take is more than
    `factor` x the median of those nearest distances. Needs at least 4 takes."""
    n = len(D)
    if factor <= 0 or n < 4:
        return list(range(n)), []
    nn = [min(D[i][j] for j in range(n) if j != i) for i in range(n)]
    lim = factor * statistics.median(nn)
    keep = [i for i in range(n) if nn[i] <= lim]
    if len(keep) < 2:
        return list(range(n)), []
    return keep, [i for i in range(n) if nn[i] > lim]


def cluster_word(D, k, min_cluster=2, split_ratio=1.3):
    """-> (clusters, medoids, note). See the comment above the Template class."""
    n = len(D)
    if n <= k:
        return [[i] for i in range(n)], list(range(n)), (f"{n} takes: each is a template" if k > 1 else "")
    kk, note = max(1, min(k, n // max(1, min_cluster))), ""
    if kk < k:
        note = f"only {n} takes"
    while kk > 1:
        _, cl, meds = kmedoids(D, kk)
        if min(len(c) for c in cl) < min_cluster:
            kk, note = kk - 1, f"a group would have < {min_cluster} takes"
            continue
        within = [D[a][b] for c in cl for x, a in enumerate(c) for b in c[x + 1:]]
        between = [D[a][b] for x, c1 in enumerate(cl) for c2 in cl[x + 1:] for a in c1 for b in c2]
        if split_ratio > 0 and within and statistics.mean(between) < split_ratio * statistics.mean(within):
            kk, note = kk - 1, "no two clear groups"
            continue
        return cl, meds, ""
    allm = list(range(n))
    return [allm], [_medoid(D, allm)], note


def build_word_templates(wt, cfg, method, opts, cache):
    """Templates of one word from its takes `wt` (sorted by time). -> (templates, info)."""
    kind, k = METHODS[method]
    word = wt[0].word
    info = {"word": word, "takes": len(wt), "dropped": [], "groups": [], "note": ""}
    if kind == "all":
        info["groups"] = [1] * len(wt)
        return [Template(word, t.name, features(t, cfg), "take", (t.name,), t.path) for t in wt], info
    n = len(wt)
    D = [[0.0] * n for _ in range(n)]
    for a in range(n):
        for b in range(a + 1, n):
            D[a][b] = D[b][a] = cache.dist(wt[a], wt[b], cfg)
    keep, drop = drop_outliers(D, opts.outlier)
    info["dropped"] = [wt[i].name for i in drop]
    clusters, medoids, info["note"] = cluster_word([[D[a][b] for b in keep] for a in keep], k,
                                                   opts.min_cluster, opts.split_ratio)
    out = []
    for gi, (c, m) in enumerate(zip(clusters, medoids)):
        members, med = [wt[keep[i]] for i in c], wt[keep[m]]
        names = tuple(t.name for t in members)
        info["groups"].append(len(members))
        if kind == "medoid" or len(members) == 1:
            out.append(Template(word, med.name, features(med, cfg), "medoid" if len(members) > 1 else "take", names, med.path))
        else:
            key = (cfg, tuple(t.path for t in members), opts.dba_iter)
            f = cache.dba.get(key)
            if f is None:
                f = cache.dba[key] = dba([features(t, cfg) for t in members], cfg, features(med, cfg), opts.dba_iter)
            label = f"#{gi + 1}" if len(clusters) > 1 else ""
            out.append(Template(word, f"DBA{label} of {len(members)} {word} takes", f, "dba", names, ""))
    return out, info


def build_templates(takes, cfg, method, opts=TemplateOpts(), cache=None):
    """Templates for every word in `takes`. -> (templates, {word: info})."""
    cache = cache or Cache()
    by_word = {}
    for t in takes:
        by_word.setdefault(t.word, []).append(t)
    out, infos = [], {}
    for w in sorted(by_word):
        tpl, infos[w] = build_word_templates(sorted(by_word[w], key=lambda t: t.stamp), cfg, method, opts, cache)
        out += tpl
    return out, infos
