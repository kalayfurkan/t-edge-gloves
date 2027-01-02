"""The recorder's first DTW: a new recording is compared with every training recording, the closest one gives the word. See notes.md.
The code comes from tools/word_lab/models.py (class Recorder), which computes the same as tools/dtw_core.py; unchanged in what it computes."""
import numpy as np
from numba import njit, prange

NAME = "The recorder's first DTW"
CLEANED = "first_dtw_100"                                       # folder in models/cleaned


@njit(parallel=True, cache=True)
def _recorder(X, T, rad):
    """Fingers, 1 - dot(quaternions)^2, acceleration, weights 1 : 1 : 0.5. Two moments that are compared may be at most rad points apart."""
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


def train(r):
    """r: the cleaned training recordings, one row per recording, with word, who, cal_time and stamp. Every recording is a template."""
    words = sorted(set(r["word"]))
    return words, r["x"], np.array([words.index(w) for w in r["word"]])


def test(model, r):
    """r: the cleaned test recordings, nothing else. -> words, scores [recording, word], higher = more likely"""
    words, T, y = model
    D = _recorder(r["x"], T, max(1, round(.15 * T.shape[1])))
    return words, np.stack([-np.log(np.maximum(D[:, y == c].min(1), 1e-12)) for c in range(len(words))], 1)
