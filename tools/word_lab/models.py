"""Every model of the word lab, for any number of words, takes and points per sign.

  m = make(SPECS["Fused DTW"]).fit(training Set, number of words)
  m.score(test Set) -> [takes, words], higher = more likely, -inf = word was never taught

Same mathematics as tools/fusion_lab/ (checked: equal scores on the 80 takes of 22-23 December), but settings that count points
are written as a share of the sign, so 25 or 150 points per sign mean the same model."""
import numpy as np
from numba import njit, prange

from data import MEDIAN

SAFE = {"reassoc", "contract", "arcp", "nsz"}                    # fast sums, but infinity still works
GROUP = np.array([0, 1, 2, 3, 4] + [5] * 9 + [6] * 3)            # channel -> 5 fingers, rotation, movement
FREEDOM = np.array([1, 1, 1, 1, 1, 3, 3.])                       # real degrees of freedom of each group


def weights(fingers=1., rotation=1., movement=.5):
    """Today's weights by default. The five fingers share theirs."""
    w = np.array([fingers / 5] * 5 + [rotation, movement])
    return w / w.sum()


W0 = weights()
SCALE = np.sqrt(np.r_[[.2] * 5, [1.] * 9, [.5] * 3] / 2.5)       # channels scaled like the DTW cost, for models without DTW


# ------------------------------------------------------------------------------------------------- DTW
@njit(fastmath=SAFE, cache=True)
def _table(x, t, w, b, rad):
    """Cheapest cost to reach every pair of moments; a pair may be at most rad points apart."""
    Lx, Lt = len(x), len(t)
    D = np.full((Lx + 1, Lt + 1), np.inf)
    D[0, 0] = 0.
    d = np.empty(7)
    for i in range(Lx):
        for j in range(max(0, i - rad), min(Lt, i + rad + 1)):
            d[:] = 0.
            for c in range(17):
                e = x[i, c] - t[j, c]
                d[GROUP[c]] += e * e
            s = b[j]
            for g in range(7):
                s += w[j, g] * d[g]
            D[i + 1, j + 1] = s + min(D[i, j], D[i, j + 1], D[i + 1, j])
    return D


@njit(cache=True)
def _back(D, i, j):
    """The step before (i, j) on the best path."""
    a, b, c = D[i - 1, j - 1], D[i - 1, j], D[i, j - 1]
    if a <= b and a <= c:
        return i - 1, j - 1
    return (i - 1, j) if b <= c else (i, j - 1)


@njit(parallel=True, cache=True)
def _dtw(X, T, W, B, rad):
    n, m, L = len(X), len(T), X.shape[1]
    out = np.empty((n, m))
    for k in prange(n * m):
        a, b = k // m, k % m
        out[a, b] = _table(X[a], T[b], W[b], B[b], rad)[L, L] / L
    return out


def dtw(X, T, w, rad, bias=None):
    """Distance of every take to every template. w: 7 group weights, or one set per template and moment."""
    m, L = len(T), T.shape[1]
    W = np.ascontiguousarray(np.broadcast_to(w, (m, L, 7)))
    return _dtw(np.ascontiguousarray(X), np.ascontiguousarray(T), W, np.zeros((m, L)) if bias is None else bias, rad)


@njit(parallel=True, cache=True)
def _align(X, T, W, rad):
    """Take p rewritten on the clock of template p. Channels beyond the 17 are carried along."""
    n, L, C = X.shape
    out, none = np.zeros((n, L, C)), np.zeros(L)
    for p in prange(n):
        D = _table(X[p], T[p], W, none, rad)
        i, j, count = L, L, np.zeros(L)
        while i > 0 and j > 0:
            for c in range(C):
                out[p, j - 1, c] += X[p, i - 1, c]
            count[j - 1] += 1
            i, j = _back(D, i, j)
        for j in range(L):
            for c in range(C):
                out[p, j, c] /= max(count[j], 1.)
    return out


def align(X, T, w, rad):
    return _align(np.ascontiguousarray(X), np.ascontiguousarray(T), np.ascontiguousarray(np.broadcast_to(w, (X.shape[1], 7))), rad)


def average(X, y, w, rad, rounds):
    """One averaged template per word -> words, templates, takes on their word's clock, template index of every take."""
    u, own = np.unique(y, return_inverse=True)
    T = np.array([X[own == k][0] for k in range(len(u))])
    for k in range(len(u)):                                      # start from the most typical take
        q = np.where(own == k)[0]
        if len(q) > 2:
            T[k] = X[q[dtw(X[q], X[q], w, rad).sum(1).argmin()]]
    n = np.bincount(own)[:, None, None]
    for _ in range(rounds):
        A = align(X, T[own], w, rad)
        T = np.zeros_like(T)
        np.add.at(T, own, A)
        T /= n
    return u, T, align(X, T[own], w, rad), own


# -------------------------------------------------------------------------------------- the recorder's DTW
@njit(parallel=True, cache=True)
def _recorder(X, T, rad):
    """tools/dtw_core.py in compiled form: fingers, 1 - dot(quaternions)^2, acceleration, weights 1 : 1 : 0.5."""
    n, m, L = len(X), len(T), X.shape[1]
    out = np.empty((n, m))
    for k in prange(n * m):
        x, t = X[k // m], T[k % m]
        prev = np.full(L + 1, np.inf)
        prev[0] = 0.
        for i in range(L):
            cur = np.full(L + 1, np.inf)
            for j in range(max(0, i - rad), min(L, i + rad + 1)):
                f = q = a = 0.
                for c in range(5):
                    f += (x[i, c] - t[j, c]) ** 2
                for c in range(5, 9):
                    q += x[i, c] * t[j, c]
                for c in range(9, 12):
                    a += (x[i, c] - t[j, c]) ** 2
                cur[j + 1] = .4 * f / 5 + .4 * (1 - min(1., q * q)) + .2 * a / 3 + min(prev[j], prev[j + 1], cur[j])
            prev = cur
        out[k // m, k % m] = prev[L] / L
    return out


def by_word(D, y, nw):
    """Every training take is a template; a word is as close as its closest take."""
    S = np.full((len(D), nw), -np.inf)
    for c in np.unique(y):
        S[:, c] = -np.log(np.maximum(D[:, y == c].min(1), 1e-12))
    return S


class Model:
    def prepare(s, S):
        """Slow per-take features, made once for all takes."""

    def fit(s, tr, nw):
        s.tr, s.nw = tr, nw
        return s

    def listen(s, heard):
        """What the model learns from signs just made in this wearing, without being told the words. None = nothing."""
        return None


class Recorder(Model):
    """The DTW that is in the recorder now: every take is a template."""

    def score(s, te, state=None):
        L = te["recorder"].shape[1]
        return by_word(_recorder(te["recorder"], s.tr["recorder"], max(1, round(.15 * L))), s.tr["y"], s.nw)


def full(S, kind):
    return np.concatenate([S[kind], S["motion"]], 2)


class Plain(Model):
    """DTW against every take. fingers: "01" = limited to 0-1, "cut" = limited to -0.5..2, "own" = own range in the take."""

    def __init__(s, fingers="01", window=.16):
        s.fingers, s.window = fingers, window

    def score(s, te, state=None):
        X = full(te, s.fingers)
        return by_word(dtw(X, full(s.tr, s.fingers), W0, round(s.window * X.shape[1])), s.tr["y"], s.nw)


# ------------------------------------------------------------------------------------- convolution, trees
def filters(X, seed=0, count=1500, width=7):
    """Random filters slide along the sign; how often and how strongly each one responds."""
    L, C = X.shape[1:]
    rg, k, out = np.random.default_rng(seed), count // 3, []
    for spacing in (1, 2, 4):
        d = max(1, round(spacing * L / 50))
        K = rg.normal(size=(width, C, k))
        K -= K.mean(0) * (rg.random(k) < .5)
        K *= rg.random((1, C, k)) < .35
        at = np.arange(L - (width - 1) * d)[:, None] + np.arange(width) * d
        r = np.einsum("nltc,tck->nlk", 3 * X[:, at], K, optimize=True)
        out += [(r > rg.normal(size=k) * .6).mean(1), r.max(1) * .3]
    return np.hstack(out)


class Conv(Model):
    """1,500 random filters (never trained) + a linear classifier on their responses."""

    def __init__(s, fingers="cut", seed=0, alpha=300.):
        s.fingers, s.seed, s.alpha, s.key = fingers, seed, alpha, f"conv {fingers} {seed}"

    def responses(s, S):
        return S.add(s.key, lambda S: filters(full(S, s.fingers) * SCALE, s.seed))

    prepare = responses

    def fit(s, tr, nw):
        A, y, s.nw = s.responses(tr), tr["y"], nw
        s.mean, s.sd = A.mean(0), A.std(0)
        s.sd = s.sd + .1 * np.median(s.sd) + 1e-9
        A = (A - s.mean) / s.sd
        s.u = np.unique(y)
        Y = np.where(y[:, None] == s.u, 1., -1.)
        s.base = Y.mean(0)
        s.coef = A.T @ np.linalg.solve(A @ A.T + s.alpha * np.eye(len(A)), Y - s.base)
        return s

    def score(s, te, state=None):
        S = np.full((len(te), s.nw), -np.inf)
        S[:, s.u] = (s.responses(te) - s.mean) / s.sd @ s.coef + s.base
        return S


def levels(X):
    """How high and low each channel goes (and how fast it changes) in the whole sign, its halves, quarters and eighths."""
    out = []
    for x in (X, np.diff(X, axis=1)):
        for k in (1, 2, 4, 8):
            for part in np.array_split(np.arange(x.shape[1]), k):
                q = np.linspace(0, 1, max(2, len(part) * 50 // X.shape[1] // 6 + 1))
                out.append(np.quantile(x[:, part], q, axis=1).transpose(1, 0, 2).reshape(len(x), -1))
    return np.hstack(out)


class Trees(Model):
    """300 extra trees."""

    def features(s, S):
        return S.add("levels", lambda S: levels(full(S, "cut") * SCALE))

    prepare = features

    def fit(s, tr, nw):
        from sklearn.ensemble import ExtraTreesClassifier
        s.nw, s.f = nw, ExtraTreesClassifier(300, max_features="sqrt", random_state=0).fit(s.features(tr), tr["y"])
        return s

    def score(s, te, state=None):
        S = np.full((len(te), s.nw), -np.inf)
        S[:, s.f.classes_] = np.log(s.f.predict_proba(s.features(te)) + 1e-3)
        return S


def standard(S):
    """Scores of one take on a common scale, so that two models can be averaged."""
    f = np.where(np.isfinite(S), S, np.nan)
    return np.where(np.isfinite(S), (S - np.nanmean(f, 1, keepdims=True)) / np.nanstd(f, 1, keepdims=True), -np.inf)


class Average(Model):
    """Several models score every word, the scores are averaged."""

    def __init__(s, *models):
        s.models = models

    def prepare(s, S):
        for m in s.models:
            m.prepare(S)

    def fit(s, tr, nw):
        for m in s.models:
            m.fit(tr, nw)
        return s

    def score(s, te, state=None):
        return sum(standard(m.score(te)) for m in s.models)


# ------------------------------------------------------------------------------------------- fused DTW
@njit(parallel=True, cache=True)
def _priced(X, R, T, w, pa, pb, lo, hi, rad, rounds=3, c0=.35):
    """DTW where every candidate word may correct each finger's gain a and offset b, but pays pa (a-1)^2 + pb b^2 for it.
    X: takes with limited finger values, R: the same fingers without limits."""
    n, m, L = len(X), len(T), X.shape[1]
    out, none, W = np.empty((n, m)), np.zeros(L), np.empty((L, 7))
    W[:] = w
    for k in prange(n * m):
        p, q = k // m, k % m
        x, t, raw = X[p], T[q], R[p]
        D = _table(x, t, W, none, rad)
        I, J, P, i, j = np.empty(2 * L, np.int64), np.empty(2 * L, np.int64), 0, L, L
        while i > 0 and j > 0:
            I[P], J[P] = i - 1, j - 1
            P += 1
            i, j = _back(D, i, j)
        total = D[L, L] / L
        for f in range(5):
            before = 0.
            for z in range(P):
                before += w[f] * (x[I[z], f] - t[J[z], f]) ** 2
            before /= L
            a, b = 1., 0.
            for r in range(rounds):                               # weighted least squares; moments that do not fit count less
                sxx = sx = s1 = sxt = st = 0.
                for z in range(P):
                    xx, tt = raw[I[z], f], t[J[z], f]
                    v = 1. / (1. + ((a * xx + b - tt) / c0) ** 2) if r else 1.
                    if tt <= lo + .02 or tt >= hi - .02:          # a template value at the limit cannot teach a slope
                        v *= .3
                    sxx += v * xx * xx
                    sx += v * xx
                    s1 += v
                    sxt += v * xx * tt
                    st += v * tt
                A, B, C = w[f] * sxx / L + pa, w[f] * sx / L, w[f] * s1 / L + pb
                E, F = w[f] * sxt / L + pa, w[f] * st / L
                det = A * C - B * B
                a, b = max(.3, (E * C - B * F) / det), (A * F - B * E) / det
            after = 0.
            for z in range(P):
                after += w[f] * (min(max(a * raw[I[z], f] + b, lo), hi) - t[J[z], f]) ** 2
            after = after / L + pa * (a - 1) ** 2 + pb * b * b
            if after < before:
                total += after - before
        out[p, q] = total
    return out


def scale_fit(x, t, w, pull, points, rounds=5, c0=.35):
    """Gain and offset per finger so that a * x + b fits t; pulled towards 'the calibration is right' (a = 1, b = 0)."""
    ab = np.tile([1., 0.], (5, 1))
    for f in range(5):
        xf, tf, wf = x[:, f], t[:, f], w[:, f]
        v = wf.copy()
        for _ in range(rounds):
            H = np.array([[(v * xf * xf).sum(), (v * xf).sum()], [(v * xf).sum(), v.sum()]]) / points + pull * np.eye(2)
            ab[f] = np.linalg.solve(H, np.array([(v * xf * tf).sum(), (v * tf).sum()]) / points + [pull, 0.])
            v = wf / (1 + ((ab[f, 0] * xf + ab[f, 1] - tf) / c0) ** 2)
        ab[f, 0] = max(ab[f, 0], .2)
    return ab


def smooth(x, sigma):
    """Along the points of a sign (axis 1)."""
    n, r = x.shape[1], int(3 * sigma + 1)
    d = np.arange(n)[:, None] - np.arange(n)
    M = np.where(abs(d) <= r, np.exp(-.5 * (d / sigma) ** 2), 0)
    return np.einsum("ab,kbg->kag", M / M.sum(1, keepdims=True), x)


class Fused(Model):
    """DTW on one averaged template per word, with the finger scale corrected before anything is compared.
      1. Training wearings are brought to one finger scale, using the words they share.
      2. table: share of the flat hand's offset (first moments of the take against the usual ones) that is taken off.
      3. price: what a word pays when it wants to correct a finger further. None = not allowed.
      Optional: listen() learns a finger scale from signs just made; tolerance (nu): moments where a word's takes differ count less."""

    def __init__(s, table=.5, price=.05, pull=.2, limits=(-.25, 1.25), fingers=1., rotation=1., movement=.5, window=.16, link=6., nu=None):
        s.table, s.price, s.pull, s.limits, s.w = table, price, pull, tuple(limits), weights(fingers, rotation, movement)
        s.window, s.link, s.nu = window, link, nu

    def signal(s, F, motion):
        return np.concatenate([np.clip(F, *s.limits), motion], -1)

    def fit(s, tr, nw):
        s.nw, F, M, y, wear = nw, tr["lin"], tr["motion"], tr["y"], tr["wear"]
        s.points = F.shape[1]
        s.rad = max(1, round(s.window * s.points))
        W, none = np.unique(wear), np.tile([1., 0.], (5, 1))
        ab = {w: none for w in W}
        for _ in range(4):
            own_ab = np.stack([ab[w] for w in wear])
            G = F * own_ab[:, None, :, 0] + own_ab[:, None, :, 1]
            s.rest = np.median(tr["rest"] * own_ab[:, :, 0] + own_ab[:, :, 1], 0)
            X = s.signal(G, M)
            s.u, s.T, A, own = average(X, y, s.w, s.rad, 3)
            many = np.bincount(own)[own] > 1                      # words with another take to compare with
            taught = [w for w in W if (many & (wear == w)).any()]
            if len(taught) < 2:
                break
            U = align(np.concatenate([F, M], 2), s.T[own], s.w, s.rad)[:, :, :5]
            for w in taught:
                q = many & (wear == w)
                ab[w] = s.wearing_scale(U[q], s.T[own[q]][:, :, :5], tr["rest"][wear == w])
            mean = np.mean([ab[w] for w in taught], 0)             # the common scale itself must not drift
            for w in taught:
                ab[w] = np.stack([ab[w][:, 0] / mean[:, 0], (ab[w][:, 1] - mean[:, 1]) / mean[:, 0]], 1)
        s.scales, s.cell, s.bias = ab, None, None
        if s.nu is not None and many.any():                        # with one take per word there is no spread to learn from
            s.tolerance(A, own)
        return s

    def wearing_scale(s, U, T, rest):
        """U, T [n, points, 5] on the same clock, rest [m, 5] the flat hands of that wearing."""
        lo, hi = s.limits
        w = np.where((T <= lo + .02) | (T >= hi - .02), .3, 1.)
        each = s.link * s.points / 50                              # one flat hand counts like this many points
        return scale_fit(np.concatenate([U.reshape(-1, 5), rest]), np.concatenate([T.reshape(-1, 5), np.repeat(s.rest[None], len(rest), 0)]),
                         np.concatenate([w.reshape(-1, 5), np.full(rest.shape, each)]), s.pull, s.points)

    def tolerance(s, A, own):
        n = np.bincount(own)
        V = np.zeros((len(s.T), s.points, 7))
        d = (A - s.T[own]) ** 2
        np.add.at(V, own, np.stack([d[..., GROUP == g].sum(-1) for g in range(7)], -1))
        V = smooth(V, .04 * s.points) / FREEDOM / np.maximum(n - 1, 1)[:, None, None]
        usual = V[n > 1].mean((0, 1)) + 1e-6
        k = (n - 1)[:, None, None]
        v = np.maximum((k * V + s.nu * usual) / (k + s.nu), .15 * usual)
        s.cell, s.bias = 1 / (2 * v), (FREEDOM / 2 * np.log(v / usual)).sum(-1)

    def score(s, te, state=None):
        if state is None:                                          # a fresh glove: only this take's own flat hand can tell
            F, price = te["lin"] + s.table * (s.rest - te["rest"])[:, None], s.price
        else:
            ab, heard = state
            F, price = te["lin"] * ab[:, 0] + ab[:, 1], None if s.price is None else s.price * (1 + heard)
        X = s.signal(F, te["motion"])
        if s.price is None:
            D = dtw(X, s.T, s.w if s.cell is None else s.cell, s.rad, s.bias)
        else:
            D = _priced(np.ascontiguousarray(X), np.ascontiguousarray(np.clip(F, -1.5, 3.)), s.T, s.w, price, price, *s.limits, s.rad)
        S = np.full((len(X), s.nw), -np.inf)
        S[:, s.u] = -D
        return S

    def listen(s, heard, rounds=3):
        """Guess the words from rotation and movement first, let their templates say what the fingers should have read, repeat."""
        F, M, rest, ab = heard["lin"], heard["motion"], heard["rest"], None
        for k in range(rounds):
            w = s.w.copy()
            if k == 0:
                w[:5] *= .15
            X = s.signal(F + s.table * (s.rest - rest)[:, None] if ab is None else F * ab[:, 0] + ab[:, 1], M)
            g = dtw(X, s.T, w, s.rad).argmin(1)
            A = align(np.concatenate([X, F], 2), s.T[g], w, s.rad)
            ab = s.wearing_scale(A[:, :, 17:], s.T[g][:, :, :5], rest)
        return ab, len(F)


# ------------------------------------------------------------------------------------------- the line-up
KINDS = {"recorder": Recorder, "plain": Plain, "conv": Conv, "trees": Trees, "fused": Fused}


def make(spec):
    """spec: dict(kind=..., settings). points, median and by_movement belong to whoever prepares the takes, see sampling()."""
    if spec["kind"] == "average":
        return Average(*(make(m) for m in spec["models"]))
    if spec["kind"] == "old idea":
        from old_ideas import Old
        return Old(spec["idea"])
    return KINDS[spec["kind"]](**{k: v for k, v in spec.items() if k not in ("kind", "points", "median", "by_movement")})


def sampling(spec):
    """How data.Data and data.batch must prepare the takes for this model: points, recorder input, median window in ms, placing."""
    rec = spec["kind"] == "recorder"
    return spec.get("points", 100 if rec else 50), rec, spec.get("median", MEDIAN), spec.get("by_movement", 0.)


OWN = dict(kind="conv", fingers="own")
SPECS = {
    "Fused DTW": dict(kind="fused"),
    "Fused DTW, no correction per word": dict(kind="fused", table=.25, price=None),              # the version that sat the round 4 test
    "Fused DTW, changing parts count less": dict(kind="fused", table=.25, price=None, nu=4.),    # tolerance per word, moment and sensor
    "Fused DTW and convolution, averaged": dict(kind="average", models=[dict(kind="fused"), OWN]),
    "DTW and convolution, averaged": dict(kind="average", models=[dict(kind="plain", fingers="01"), OWN]),
    "DTW, finger values limited to 0-1": dict(kind="plain", fingers="01"),
    "Convolution": dict(kind="conv", fingers="cut"),
    "Trees": dict(kind="trees"),
    "DTW in the recorder now": dict(kind="recorder"),
}
PICK = "Fused DTW"                                                # the model to beat, chosen on 20 words
