"""Fused DTW: one averaged template per word, with the finger scale corrected before anything is compared. See notes.md.
The code comes from tools/word_lab/models.py (class Fused with its standard settings) and tools/word_lab/data.py (wearing), unchanged in what it computes."""
import numpy as np
from numba import njit, prange

NAME = "Fused DTW"
CLEANED = "points_50"                                           # folder in models/cleaned

SAFE = {"reassoc", "contract", "arcp", "nsz"}                    # fast sums, but infinity still works
GROUP = np.array([0, 1, 2, 3, 4] + [5] * 9 + [6] * 3)            # channel -> 5 fingers, rotation, movement
FINGERS, ROTATION, MOVEMENT = 1., 1., .5                         # how much each part counts; the five fingers share theirs
WINDOW = .16                                                     # two moments that are compared may be this share of the sign apart
TABLE = .5                                                       # share of the flat hand's offset at the start that is taken off
PRICE = .05                                                      # what a word pays when it wants to correct a finger further
PULL = .2                                                        # how strongly the finger scale of a wearing is held at "the calibration is right"
LIMITS = (-.25, 1.25)                                            # finger values are cut off here
LINK = 6.                                                        # one flat hand counts like this many points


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
    """7 group weights -> one weight per moment and channel."""
    return np.ascontiguousarray(np.broadcast_to(w, (*shape, 7))[..., GROUP])


@njit(cache=True)
def _back(D, i, j):
    """The step before (i, j) on the best path."""
    a, b, c = D[i - 1, j - 1], D[i - 1, j], D[i, j - 1]
    if a <= b and a <= c:
        return i - 1, j - 1
    return (i - 1, j) if b <= c else (i, j - 1)


@njit(parallel=True, cache=True)
def _align(X, T, W, rad):
    """Recording p rewritten on the clock of template p. Channels beyond the 17 are carried along."""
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
    """Distance of recording A[p] to recording B[p]."""
    out, none, L = np.empty(len(A)), np.zeros(X.shape[1]), X.shape[1]
    for p in prange(len(A)):
        out[p] = _table(X[A[p]], X[B[p]], W, none, rad)[L, L] / L
    return out


def average(X, y, w, rad, rounds):
    """One averaged template per word -> words, templates, template index of every recording."""
    u, own = np.unique(y, return_inverse=True)
    A, B = np.nonzero(np.triu(own[:, None] == own, 1))           # start from the most typical recording: closest to the others of its word
    d = _within(np.ascontiguousarray(X), A, B, per_channel(w, X.shape[1]), rad)
    far = np.bincount(A, d, len(X)) + np.bincount(B, d, len(X))
    T = np.array([X[q[far[q].argmin()] if len(q) > 2 else q[0]] for q in (np.where(own == k)[0] for k in range(len(u)))])
    share = (own == np.arange(len(u))[:, None]) / np.bincount(own)[:, None]
    for _ in range(rounds):
        T = (share @ align(X, T[own], w, rad).reshape(len(X), -1)).reshape(T.shape)
    return u, T, own


@njit(parallel=True, cache=True)
def _priced(X, R, T, w, pa, pb, lo, hi, rad, rounds=3, c0=.35):
    """DTW where every candidate word may correct each finger's gain a and offset b, but pays pa (a-1)^2 + pb b^2 for it.
    X: recordings with limited finger values, R: the same fingers without limits."""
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


def wearing(cal_time):
    """Recordings with the same calibration belong together. The first four rounds keep the grouping of the earliest experiments."""
    c = cal_time
    if c < "2026-12-22T22:19":
        return "round 1" if c < "2026-12-22T21:00" else "round 2" if c < "2026-12-22T21:42" else "round 3" if c < "2026-12-22T22:03" else "round 4"
    return c


class Fused:
    def __init__(s):
        w = np.array([FINGERS / 5] * 5 + [ROTATION, MOVEMENT])
        s.w = w / w.sum()

    def signal(s, F, motion):
        return np.concatenate([np.clip(F, *LIMITS), motion], -1)

    def wearing_scale(s, U, T, rest):
        """U, T [n, points, 5] on the same clock, rest [m, 5] the flat hands of that wearing."""
        lo, hi = LIMITS
        w = np.where((T <= lo + .02) | (T >= hi - .02), .3, 1.)
        each = LINK * s.points / 50
        return scale_fit(np.concatenate([U.reshape(-1, 5), rest]), np.concatenate([T.reshape(-1, 5), np.repeat(s.rest[None], len(rest), 0)]),
                         np.concatenate([w.reshape(-1, 5), np.full(rest.shape, each)]), PULL, s.points)

    def fit(s, F, M, rest, y, wear):
        """Finds one template per word and one finger scale per wearing together: each one is improved four times with the other.
        F finger values, M rotation and acceleration, y word index, wear wearing index."""
        s.points = F.shape[1]
        s.rad = max(1, round(WINDOW * s.points))
        W, none = np.unique(wear), np.tile([1., 0.], (5, 1))
        ab = {w: none for w in W}
        for _ in range(4):
            own_ab = np.stack([ab[w] for w in wear])
            G = F * own_ab[:, None, :, 0] + own_ab[:, None, :, 1]
            s.rest = np.median(rest * own_ab[:, :, 0] + own_ab[:, :, 1], 0)
            X = s.signal(G, M)
            s.u, s.T, own = average(X, y, s.w, s.rad, 3)
            many = np.bincount(own)[own] > 1                      # words with another recording to compare with
            taught = [w for w in W if (many & (wear == w)).any()]
            if len(taught) < 2:
                break
            U = align(np.concatenate([F, M], 2), s.T[own], s.w, s.rad)[:, :, :5]
            for w in taught:
                q = many & (wear == w)
                ab[w] = s.wearing_scale(U[q], s.T[own[q]][:, :, :5], rest[wear == w])
            mean = np.mean([ab[w] for w in taught], 0)             # the common scale itself must not drift
            for w in taught:
                ab[w] = np.stack([ab[w][:, 0] / mean[:, 0], (ab[w][:, 1] - mean[:, 1]) / mean[:, 0]], 1)
        return s

    def distances(s, lin, rest, motion):
        """Of every recording to every word's template. A fresh glove: only the recording's own flat hand tells how the fingers read."""
        F = lin + TABLE * (s.rest - rest)[:, None]
        X = s.signal(F, motion)
        return _priced(np.ascontiguousarray(X), np.ascontiguousarray(np.clip(F, -1.5, 3.)), s.T, s.w, PRICE, PRICE, *LIMITS, s.rad)


def train(r):
    """r: the cleaned training recordings, one row per recording, with word, who, cal_time and stamp."""
    words = sorted(set(r["word"]))
    groups = [wearing(c) for c in r["cal_time"]]
    order = sorted(set(groups), key=lambda g: min(s for s, x in zip(r["stamp"], groups) if x == g))
    y, wear = np.array([words.index(w) for w in r["word"]]), np.array([order.index(g) for g in groups])
    return words, Fused().fit(r["lin"], r["motion"], r["rest"], y, wear)


def test(model, r):
    """r: the cleaned test recordings, nothing else. -> words, scores [recording, word], higher = more likely"""
    words, m = model
    return words, -m.distances(r["lin"], r["rest"], r["motion"])
