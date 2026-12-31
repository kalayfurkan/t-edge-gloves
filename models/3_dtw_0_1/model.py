"""DTW, finger values limited to 0-1: a new recording is compared with every training recording, the closest one gives the word. See notes.md.
The code comes from tools/word_lab/models.py (class Plain), unchanged in what it computes."""
import numpy as np
from numba import njit, prange

NAME = "DTW, finger values limited to 0-1"
CLEANED = "points_50"                                           # folder in models/cleaned

SAFE = {"reassoc", "contract", "arcp", "nsz"}                    # fast sums, but infinity still works
GROUP = np.array([0, 1, 2, 3, 4] + [5] * 9 + [6] * 3)            # channel -> 5 fingers, rotation, movement
FINGERS, ROTATION, MOVEMENT = 1., 1., .5                         # how much each part counts; the five fingers share theirs
WINDOW = .16                                                     # two moments that are compared may be this share of the sign apart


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


def signal(r):
    return np.concatenate([r["01"], r["motion"]], 2)


def train(r):
    """r: the cleaned training recordings, one row per recording, with word, who, cal_time and stamp. Every recording is a template."""
    words = sorted(set(r["word"]))
    return words, signal(r), np.array([words.index(w) for w in r["word"]])


def test(model, r):
    """r: the cleaned test recordings, nothing else. -> words, scores [recording, word], higher = more likely"""
    words, T, y = model
    D = dtw(signal(r), T)
    return words, np.stack([-np.log(np.maximum(D[:, y == c].min(1), 1e-12)) for c in range(len(words))], 1)
