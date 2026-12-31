"""Fable's model: every recording is 133 numbers, linear discriminant analysis draws the borders between the words. See notes.md.
The code comes from make_model() in fable_work/runs/all_recordings/work/common.py, unchanged in what it computes."""
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

NAME = "Fable's model"
CLEANED = "fable"                                               # folder in models/cleaned


def train(r):
    """r: the cleaned training recordings, one row per recording, with word, who, cal_time and stamp."""
    order = np.lexsort((r["stamp"], r["who"], r["word"]))        # the order Fable's scripts use
    return make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")).fit(r["x"][order], r["word"][order])


def test(model, r):
    """r: the cleaned test recordings, nothing else. -> words, scores [recording, word], higher = more likely; how sure it is"""
    return list(model.classes_), model.decision_function(r["x"]), model.predict_proba(r["x"]).max(1)
