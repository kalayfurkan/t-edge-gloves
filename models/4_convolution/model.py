"""Convolution: 1,500 random filters slide along the sign, a linear classifier learns from how often and how strongly each one responds. See notes.md.
The code comes from tools/word_lab/models.py (filters, class Conv), unchanged in what it computes."""
import numpy as np

NAME = "Convolution"
CLEANED = "points_50"                                           # folder in models/cleaned

GROUP = np.array([0, 1, 2, 3, 4] + [5] * 9 + [6] * 3)            # channel -> 5 fingers, rotation, movement
FINGERS, ROTATION, MOVEMENT = 1., 1., .5                         # how much each part counts; the five fingers share theirs
COUNT, LENGTH, SEED = 1500, 7, 0                                 # filters, points per filter, start of the random numbers (always the same filters)
ALPHA = 300.                                                     # how strongly the linear classifier is held back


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


def responses(r):
    w = np.array([FINGERS / 5] * 5 + [ROTATION, MOVEMENT])
    return filters(np.concatenate([r["cut"], r["motion"]], 2) * np.sqrt((w / w.sum())[GROUP]))


def train(r):
    """r: the cleaned training recordings, one row per recording, with word, who, cal_time and stamp."""
    A, words = responses(r), sorted(set(r["word"]))
    y = np.array([words.index(w) for w in r["word"]])
    mean, sd = A.mean(0), A.std(0)
    sd = sd + .1 * np.median(sd) + 1e-9
    A = (A - mean) / sd
    Y = np.where(y[:, None] == np.arange(len(words)), 1., -1.)
    base = Y.mean(0)
    coef = A.T @ np.linalg.solve((A @ A.T).astype(float) + ALPHA * np.eye(len(A)), Y - base)
    return words, mean, sd, coef, base


def test(model, r):
    """r: the cleaned test recordings, nothing else. -> words, scores [recording, word], higher = more likely"""
    words, mean, sd, coef, base = model
    return words, (responses(r) - mean) / sd @ coef + base
