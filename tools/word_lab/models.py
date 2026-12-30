"""Every model of the word lab, for any number of words, takes and points per sign.

  m = make(SPECS["Fused DTW"]).fit(training Set, number of words)
  m.score(asked Set) -> [takes, words], higher = more likely, -inf = word was never taught
  m.answer(asked Set) -> the word of every take and how sure the model is; a limit on that rejects untaught words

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


def scale(fingers=1., rotation=1., movement=.5):
    """Channels scaled like the DTW cost, for models without DTW."""
    return np.sqrt(weights(fingers, rotation, movement)[GROUP])


W0, SCALE = weights(), scale()


# ------------------------------------------------------------------------------------------------- DTW
@njit(fastmath=SAFE, cache=True)
def _table(x, t, w, b, rad):
    """Cheapest cost to reach every pair of moments; a pair may be at most rad points apart. w: weight per moment of t and channel."""
    Lx, Lt = len(x), len(t)
    D = np.full((Lx + 1, Lt + 1), np.inf)
    D[0, 0] = 0.
    for i in range(Lx):
        xi, before, now, left = x[i], D[i], D[i + 1], np.inf
        for j in range(max(0, i - rad), min(Lt, i + rad + 1)):
            tj, wj, s = t[j], w[j], 0.
            for c in range(16):                                    # 16 + 1: sixteen channels fit the processor's registers (2x faster)
                e = xi[c] - tj[c]
                s += wj[c] * e * e
            e = xi[16] - tj[16]
            left = b[j] + s + wj[16] * e * e + min(before[j], before[j + 1], left)
            now[j + 1] = left
    return D


def per_channel(w, *shape):
    """7 group weights (or one set per template and moment) -> one weight per channel."""
    return np.ascontiguousarray(np.broadcast_to(w, (*shape, 7))[..., GROUP])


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
    return _dtw(np.ascontiguousarray(X), np.ascontiguousarray(T), per_channel(w, m, L), np.zeros((m, L)) if bias is None else bias, rad)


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
    return _align(np.ascontiguousarray(X), np.ascontiguousarray(T), per_channel(w, X.shape[1]), rad)


@njit(parallel=True, cache=True)
def _within(X, A, B, W, rad):
    """Distance of take A[p] to take B[p]."""
    out, none, L = np.empty(len(A)), np.zeros(X.shape[1]), X.shape[1]
    for p in prange(len(A)):
        out[p] = _table(X[A[p]], X[B[p]], W, none, rad)[L, L] / L
    return out


def average(X, y, w, rad, rounds):
    """One averaged template per word -> words, templates, takes on their word's clock, template index of every take."""
    u, own = np.unique(y, return_inverse=True)
    A, B = np.nonzero(np.triu(own[:, None] == own, 1))           # start from the most typical take: closest to the others of its word
    d = _within(np.ascontiguousarray(X), A, B, per_channel(w, X.shape[1]), rad)
    far = np.bincount(A, d, len(X)) + np.bincount(B, d, len(X))
    T = np.array([X[q[far[q].argmin()] if len(q) > 2 else q[0]] for q in (np.where(own == k)[0] for k in range(len(u)))])
    share = (own == np.arange(len(u))[:, None]) / np.bincount(own)[:, None]
    for _ in range(rounds):
        T = (share @ align(X, T[own], w, rad).reshape(len(X), -1)).reshape(T.shape)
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
    def prepare(s, S, base=None):
        """Slow per-take features, made once for all takes. base: the takes that will be learned, if they are not S itself."""

    def fit(s, tr, nw):
        s.tr, s.nw = tr, nw
        return s

    def answer(s, te):
        S = s.score(te)
        return S.argmax(1), S.max(1)

    def listen(s, heard):
        """What the model learns from signs just made in this wearing, without being told the words. None = nothing."""
        return None


class Nearest(Model):
    """Every take is a template. prepare() compares all takes with all takes once, so that a test only has to look the distances up."""

    def prepare(s, S, base=None):
        S.add(s.key, lambda S: s.distances(S, base or S))

    def score(s, te, state=None):
        return by_word(te[s.key][:, s.tr["id"]] if s.key in te.a else s.distances(te, s.tr), s.tr["y"], s.nw)


class Recorder(Nearest):
    """The DTW that is in the recorder now."""
    key = "distances recorder"

    def distances(s, te, tr):
        return _recorder(te["recorder"], tr["recorder"], max(1, round(.15 * te["recorder"].shape[1])))


def full(S, kind):
    return np.concatenate([S[kind], S["motion"]], 2)


class Plain(Nearest):
    """DTW against every take. fingers: "01" = limited to 0-1, "cut" = limited to -0.5..2, "own" = own range in the take, "flat" = measured
    from the flat hand at the start of the take."""

    def __init__(s, fingers="01", window=.16, share=1., rotation=1., movement=.5):
        s.fingers, s.window, s.w = fingers, window, weights(share, rotation, movement)
        s.key = f"distances {fingers} {window} {share} {rotation} {movement}"

    def distances(s, te, tr):
        X = full(te, s.fingers)
        return dtw(X, full(tr, s.fingers), s.w, max(1, round(s.window * X.shape[1])))


# ------------------------------------------------------------------------------------- convolution, trees
def filters(X, seed=0, count=1500, length=7, thirds=1):
    """Random filters of some points slide along the sign; how often and how strongly each one responds. thirds = 3: also in each third of
    the sign, with a quarter of the filters, so that the number of responses stays 2 x count."""
    L, C = X.shape[1:]
    rg, k, out = np.random.default_rng(seed), count // 3 // (1 + thirds if thirds > 1 else 1), []
    for spacing in (1, 2, 4):
        d = max(1, round(spacing * L / 50))
        K = rg.normal(size=(length, C, k))
        K -= K.mean(0) * (rg.random(k) < .5)
        K *= rg.random((1, C, k)) < .35
        at = np.arange(L - (length - 1) * d)[:, None] + np.arange(length) * d
        r = np.einsum("nltc,tck->nlk", 3 * X[:, at], K, optimize=True)
        on = r > rg.normal(size=k) * .6
        out += [on.mean(1), r.max(1) * .3]
        if thirds > 1:
            out += [f(x, 1) * z for q in np.array_split(np.arange(r.shape[1]), min(thirds, r.shape[1])) for f, x, z in ((np.mean, on[:, q], 1.), (np.max, r[:, q], .3))]
    return np.hstack(out)


def small_turns(n, degrees, rg, axis=None):
    """n random rotation matrices, about a random axis or the given one."""
    a = np.radians(rg.normal(0, degrees, n))
    k = rg.normal(size=(n, 3)) if axis is None else np.tile(np.array(axis, float), (n, 1))
    k /= np.linalg.norm(k, axis=1, keepdims=True)
    K = np.zeros((n, 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -k[:, 2], k[:, 1], k[:, 2], -k[:, 0], -k[:, 1], k[:, 0]
    return np.eye(3) + np.sin(a)[:, None, None] * K + (1 - np.cos(a))[:, None, None] * (K @ K)


def worn_again(S, fingers, shake, rg):
    """A copy of every take as if the glove had been put on once more: each finger's scale and zero a little different, the start direction
    and the hand on the table turned a little. shake .1 = 10% of the finger range and 3 degrees. "own" has no scale to change."""
    n, L = S["lin"].shape[:2]
    gain, zero = np.exp(rg.normal(0, shake, (n, 1, 5))), rg.normal(0, shake, (n, 1, 5))
    lo, hi = {"01": (0, 1)}.get(fingers, (-.5, 2))
    base = S["lin"] - S["rest"][:, None] if fingers == "flat" else S["lin"]
    F = S["own"] if fingers == "own" else np.clip(base * gain + zero * (.5 if fingers == "flat" else 1), lo, hi)
    R, A = S["motion"][:, :, :9].reshape(n, L, 3, 3), S["motion"][:, :, 9:]
    Z, E = small_turns(n, 30 * shake, rg, (0, 0, 1))[:, None], small_turns(n, 30 * shake, rg)[:, None]
    return np.concatenate([F, (Z @ R @ Z.swapaxes(2, 3) @ E).reshape(n, L, 9), (Z @ A[..., None])[..., 0]], 2)


class Conv(Model):
    """1,500 random filters (never trained) + a linear classifier on their responses. alpha: how strongly the classifier is held back.
    share, rotation, movement: how strongly fingers, rotation and acceleration reach the filters.
    copies, shake: the classifier also learns this many altered copies of every training take, see worn_again()."""

    def __init__(s, fingers="cut", seed=0, alpha=300., count=1500, length=7, thirds=1, share=1., rotation=1., movement=.5, copies=0, shake=.1):
        s.fingers, s.alpha, s.how, s.scale = fingers, alpha, (seed, count, length, thirds), scale(share, rotation, movement)
        s.key, s.copies, s.shake = f"conv {fingers} {s.how} {share} {rotation} {movement}", copies, shake

    def responses(s, S, base=None):
        return S.add(s.key, lambda S: filters(full(S, s.fingers) * s.scale, *s.how))

    def altered(s, S):
        """[takes, copies, responses]"""
        rg = np.random.default_rng(7)
        return S.add(f"{s.key} {s.copies} {s.shake}", lambda S: np.stack([filters(worn_again(S, s.fingers, s.shake, rg) * s.scale, *s.how) for _ in range(s.copies)], 1).astype(np.float32))

    def prepare(s, S, base=None):
        s.responses(S)
        if s.copies and base is None:
            s.altered(S)

    def fit(s, tr, nw):
        A, y, s.nw = s.responses(tr), tr["y"], nw
        if s.copies:
            A, y = np.concatenate([A.astype(np.float32), s.altered(tr).reshape(-1, A.shape[1])]), np.concatenate([y, np.repeat(y, s.copies)])
        s.mean, s.sd = A.mean(0), A.std(0)
        s.sd = s.sd + .1 * np.median(s.sd) + 1e-9
        A = (A - s.mean) / s.sd
        s.u = np.unique(y)
        Y = np.where(y[:, None] == s.u, 1., -1.)
        s.base = Y.mean(0)
        s.coef = A.T @ np.linalg.solve((A @ A.T).astype(float) + s.alpha * np.eye(len(A)), Y - s.base)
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

    def features(s, S, base=None):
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
    """Several models score every word, the scores are averaged. shares: how much each one counts. judge: how much each model's own score
    for the named word counts when it is said how sure the answer is; None = the averaged score."""

    def __init__(s, *models, shares=None, judge=None):
        s.models, s.shares, s.judge = models, shares or [1.] * len(models), judge

    def prepare(s, S, base=None):
        for m in s.models:
            m.prepare(S, base)

    def fit(s, tr, nw):
        for m in s.models:
            m.fit(tr, nw)
        return s

    def score(s, te, state=None):
        return s.join([m.score(te) for m in s.models])

    def join(s, parts):
        return sum(a * standard(p) for a, p in zip(s.shares, parts))

    def decide(s, parts):
        S = s.join(parts)
        k = S.argmax(1)
        if s.judge is None:
            return k, S.max(1)
        return k, sum(a * p[np.arange(len(k)), k] for a, p in zip(s.judge, parts) if a)

    def answer(s, te):
        return s.decide([m.score(te) for m in s.models])


class PerPerson(Model):
    """The same model taught separately with the takes of each person: one template per word and person. When it is asked, both parts
    score every word and the better score counts. Nobody tells it who is signing."""

    def __init__(s, model, maker=None):
        s.new = lambda: (maker or make)(model)

    def prepare(s, S, base=None):
        s.new().prepare(S, base)

    def fit(s, tr, nw):
        s.parts = [s.new().fit(tr.take(tr["who"] == p), nw) for p in np.unique(tr["who"])]
        return s

    def score(s, te, state=None):
        return np.max([m.score(te) for m in s.parts], 0)


# ------------------------------------------------------------------------------------------- fused DTW
@njit(parallel=True, cache=True)
def _priced(X, R, T, w, pa, pb, lo, hi, rad, rounds=3, c0=.35):
    """DTW where every candidate word may correct each finger's gain a and offset b, but pays pa (a-1)^2 + pb b^2 for it.
    X: takes with limited finger values, R: the same fingers without limits."""
    n, m, L = len(X), len(T), X.shape[1]
    out, none, W = np.empty((n, m)), np.zeros(L), np.empty((L, 17))
    for c in range(17):
        W[:, c] = w[GROUP[c]]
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


@njit(fastmath=SAFE, cache=True)
def scale_fit(x, t, w, pull, points, rounds=5, c0=.35):
    """Gain and offset per finger so that a * x + b fits t; pulled towards 'the calibration is right' (a = 1, b = 0)."""
    ab = np.empty((5, 2))
    for f in range(5):
        a, b = 1., 0.
        for r in range(rounds):
            sxx = sx = s1 = sxt = st = 0.
            for i in range(len(x)):
                xx, tt = x[i, f], t[i, f]
                v = w[i, f] / (1. + ((a * xx + b - tt) / c0) ** 2) if r else w[i, f]
                sxx += v * xx * xx
                sx += v * xx
                s1 += v
                sxt += v * xx * tt
                st += v * tt
            A, B, C, E, F = sxx / points + pull, sx / points, s1 / points + pull, sxt / points + pull, st / points
            det = A * C - B * B
            a, b = (E * C - B * F) / det, (A * F - B * E) / det
        ab[f, 0], ab[f, 1] = max(a, .2), b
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
        np.add.at(V, own, np.stack([d[..., GROUP == g].sum(-1) for g in range(7)], -1))      # small arrays, called once per fit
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
KINDS = {"recorder": Recorder, "plain": Plain, "conv": Conv, "trees": Trees, "fused": Fused, "per person": PerPerson}


def make(spec):
    """spec: dict(kind=..., settings). points, median, by_movement and margin belong to whoever prepares the takes, see sampling()."""
    if spec["kind"] == "average":
        return Average(*(make(m) for m in spec["models"]), shares=spec.get("shares"), judge=spec.get("judge"))
    if spec["kind"] == "old idea":
        from old_ideas import Old
        return Old(spec["idea"])
    return KINDS[spec["kind"]](**{k: v for k, v in spec.items() if k not in ("kind", *SAMPLING)})


SAMPLING = ("points", "median", "by_movement", "margin")


def sampling(spec):
    """How data.Data and data.batch must prepare the takes for this model: points, recorder input, median window in ms, placing, margin in s."""
    rec = spec["kind"] == "recorder"
    return spec.get("points", 100 if rec else 50), rec, spec.get("median", MEDIAN), spec.get("by_movement", 0.), spec.get("margin", 0.)


def per_person(spec):
    return dict(kind="per person", model=spec)


OWN = dict(kind="conv", fingers="own")
SPECS = {                                                          # the models of the 31 words with the settings they had then: only a starting point
    "Fused DTW": dict(kind="fused"),
    "Fused DTW, no correction per word": dict(kind="fused", table=.25, price=None),
    "Fused DTW, changing parts count less": dict(kind="fused", table=.25, price=None, nu=4.),    # tolerance per word, moment and sensor
    "Fused DTW and convolution, averaged": dict(kind="average", models=[dict(kind="fused"), OWN]),
    "DTW and convolution, averaged": dict(kind="average", models=[dict(kind="plain", fingers="01"), OWN]),
    "DTW, finger values limited to 0-1": dict(kind="plain", fingers="01"),
    "Convolution": dict(kind="conv", fingers="cut"),
    "Trees": dict(kind="trees"),
    "DTW in the recorder now": dict(kind="recorder"),
}
# One template per word above, one per word and person here. The other models have no templates to split: DTW 0-1 and the recorder's DTW
# compare with every single take, convolution and trees learn from all takes at once.
TWO = ", template per person"
PEOPLE = {n + TWO: per_person(SPECS[n]) for n in ("Fused DTW", "Fused DTW, no correction per word", "Fused DTW, changing parts count less")}
PEOPLE["Fused DTW and convolution, averaged" + TWO] = dict(kind="average", models=[per_person(dict(kind="fused")), OWN])
