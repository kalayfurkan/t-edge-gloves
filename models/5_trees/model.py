"""Trees: 300 extra trees on how high and low each channel goes in the whole sign, its halves, quarters and eighths. See notes.md.
The code comes from tools/word_lab/models.py (levels, class Trees), unchanged in what it computes."""
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

NAME = "Trees"
CLEANED = "points_50"                                           # folder in models/cleaned

GROUP = np.array([0, 1, 2, 3, 4] + [5] * 9 + [6] * 3)            # channel -> 5 fingers, rotation, movement
FINGERS, ROTATION, MOVEMENT = 1., 1., .5                         # how much each part counts; the five fingers share theirs


def levels(X):
    """How high and low each channel goes (and how fast it changes) in the whole sign, its halves, quarters and eighths."""
    out = []
    for x in (X, np.diff(X, axis=1)):
        for k in (1, 2, 4, 8):
            for part in np.array_split(np.arange(x.shape[1]), k):
                q = np.linspace(0, 1, max(2, len(part) * 50 // X.shape[1] // 6 + 1))
                out.append(np.quantile(x[:, part], q, axis=1).transpose(1, 0, 2).reshape(len(x), -1))
    return np.hstack(out)


def features(r):
    w = np.array([FINGERS / 5] * 5 + [ROTATION, MOVEMENT])
    return levels(np.concatenate([r["cut"], r["motion"]], 2) * np.sqrt((w / w.sum())[GROUP]))


def train(r):
    """r: the cleaned training recordings, one row per recording, with word, who, cal_time and stamp."""
    words = sorted(set(r["word"]))
    return words, ExtraTreesClassifier(300, max_features="sqrt", random_state=0).fit(features(r), np.array([words.index(w) for w in r["word"]]))


def test(model, r):
    """r: the cleaned test recordings, nothing else. -> words, scores [recording, word], higher = more likely"""
    words, trees = model
    return words, np.log(trees.predict_proba(features(r)) + 1e-3)
