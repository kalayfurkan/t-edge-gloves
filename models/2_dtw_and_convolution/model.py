"""DTW and convolution, averaged: both models score every word, the scores are brought to one scale and added. See notes.md.
The DTW is the one of model 3. The convolution is the one of model 4, but every finger is measured on its own range in the recording.
The code comes from tools/word_lab/models.py (classes Plain, Conv and Average), unchanged in what it computes."""
import numpy as np
from numba import njit, prange

NAME = "DTW and convolution, averaged"
CLEANED = "points_50"                                           # folder in models/cleaned

SAFE = {"reassoc", "contract", "arcp", "nsz"}                    # fast sums, but infinity still works
GROUP = np.array([0, 1, 2, 3, 4] + [5] * 9 + [6] * 3)            # channel -> 5 fingers, rotation, movement
FINGERS, ROTATION, MOVEMENT = 1., 1., .5                         # how much each part counts; the five fingers share theirs
WINDOW = .16                                                     # DTW: two moments that are compared may be this share of the sign apart
COUNT, LENGTH, SEED = 1500, 7, 0                                 # filters, points per filter, start of the random numbers (always the same filters)
ALPHA = 300.                                                     # how strongly the linear classifier is held back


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


@njit(parallel=True, cache=True)
def _dtw(X, T, W, B, rad):
    n, m, L = len(X), len(T), X.shape[1]
    out = np.empty((n, m))
    for k in prange(n * m):
        a, b = k // m, k % m
        out[a, b] = _table(X[a], T[b], W[b], B[b], rad)[L, L] / L
    return out


def dtw(X, T):
    """Distance of every recording in X to every recording in T."""
    m, L = len(T), T.shape[1]
    w = np.array([FINGERS / 5] * 5 + [ROTATION, MOVEMENT])
    W = np.ascontiguousarray(np.broadcast_to(w / w.sum(), (m, L, 7))[..., GROUP])
    return _dtw(np.ascontiguousarray(X), np.ascontiguousarray(T), W, np.zeros((m, L)), max(1, round(WINDOW * L)))


def filters(X):
    """Random filters slide along the sign; how often and how strongly each one responds."""
    L, C = X.shape[1:]
    rg, k, out = np.random.default_rng(SEED), COUNT // 3, []
    for spacing in (1, 2, 4):
        d = max(1, round(spacing * L / 50))
        K = rg.normal(size=(LENGTH, C, k))
        K -= K.mean(0) * (rg.random(k) < .5)
        K *= rg.random((1, C, k)) < .35
        at = np.arange(L - (LENGTH - 1) * d)[:, None] + np.arange(LENGTH) * d
        r = np.einsum("nltc,tck->nlk", 3 * X[:, at], K, optimize=True)
        on = r > rg.normal(size=k) * .6
        out += [on.mean(1), r.max(1) * .3]
    return np.hstack(out)


def signal(r, fingers):
    return np.concatenate([r[fingers], r["motion"]], 2)


def responses(r):
    w = np.array([FINGERS / 5] * 5 + [ROTATION, MOVEMENT])
    return filters(signal(r, "own") * np.sqrt((w / w.sum())[GROUP]))


def standard(S):
    """Scores of one recording on a common scale, so that two models can be averaged."""
    return (S - S.mean(1, keepdims=True)) / S.std(1, keepdims=True)


def train(r):
    """r: the cleaned training recordings, one row per recording, with word, who, cal_time and stamp."""
    words = sorted(set(r["word"]))
    y = np.array([words.index(w) for w in r["word"]])
    A = responses(r)
    mean, sd = A.mean(0), A.std(0)
    sd = sd + .1 * np.median(sd) + 1e-9
    A = (A - mean) / sd
    Y = np.where(y[:, None] == np.arange(len(words)), 1., -1.)
    base = Y.mean(0)
    coef = A.T @ np.linalg.solve((A @ A.T).astype(float) + ALPHA * np.eye(len(A)), Y - base)
    return words, y, signal(r, "01"), (mean, sd, coef, base)


def test(model, r):
    """r: the cleaned test recordings, nothing else. -> words, scores [recording, word], higher = more likely"""
    words, y, T, (mean, sd, coef, base) = model
    D = dtw(signal(r, "01"), T)
    by_dtw = np.stack([-np.log(np.maximum(D[:, y == c].min(1), 1e-12)) for c in range(len(words))], 1)
    by_conv = (responses(r) - mean) / sd @ coef + base
    return words, standard(by_dtw) + standard(by_conv)
