"""Astra DBA-Scale ("DBA-Scale + Joint"): one averaged template per word and person, compared with DTW that may correct the fingers. See notes.md.
engine/study_dtw.cpp is an unchanged copy from astra_work/tools/phase1. This file is the class Gallery of study_match.py there, with the settings of
DBA-Scale, unchanged in what it computes. It needs the C++ compiler g++; the engine is compiled once."""
import ctypes as ct
import hashlib
import os
import pathlib
import subprocess
import sys
from collections import defaultdict
from itertools import groupby
from statistics import median

import numpy as np

NAME = "Astra DBA-Scale"
CLEANED = "astra"                                               # folder in models/cleaned

HERE = pathlib.Path(__file__).resolve().parent
CHANNELS, VALUES = 14, 32 * 14                                   # 32 steps x 14 values
PASSES = 5                                                       # rounds of averaging per template


def library():
    """The engine, compiled when it is not there yet or was changed."""
    source = HERE / "engine" / "study_dtw.cpp"
    win = sys.platform == "win32"
    file = HERE / "build" / (hashlib.sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16] + (".dll" if win else ".so"))
    if not file.exists():
        file.parent.mkdir(exist_ok=True)
        part = file.with_suffix(f".{os.getpid()}.tmp")
        try:
            subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-O3", "-ffp-contract=off", "-shared", "-static" if win else "-fPIC",
                            str(source), "-o", str(part)], check=True)
        except FileNotFoundError:
            raise RuntimeError("this model needs the C++ compiler g++ (C++17)") from None
        part.replace(file)
    lib = ct.CDLL(str(file))
    fp = ct.POINTER(ct.c_float)
    lib.compare_batch.argtypes = [fp, fp, ct.c_int, fp, ct.c_int, fp]
    lib.prototype.argtypes = [fp, ct.c_int, fp, ct.c_int, fp]
    lib.fit_diagonal.argtypes = [fp, ct.POINTER(ct.c_int), ct.c_int, fp]
    lib.compare_batch.restype = lib.prototype.restype = lib.fit_diagonal.restype = None
    return lib


def floats(x):
    return x.ctypes.data_as(ct.POINTER(ct.c_float))


class Gallery:
    def __init__(s, x, word, who, cal_time):
        """x [recording, 448], sorted by word, person and time."""
        s.lib = library()
        sizes = [len(list(g)) for _, g in groupby(word)]
        s.w = np.zeros(CHANNELS, np.float32)
        s.lib.fit_diagonal(floats(x), (ct.c_int*len(sizes))(*sizes), len(sizes), floats(s.w))
        s.keys, protos = [], []
        for key, ix in groupby(range(len(x)), key=lambda i: (word[i], who[i])):
            ix, out = list(ix), np.zeros(VALUES, np.float32)
            s.lib.prototype(floats(x[ix[0]:ix[-1] + 1]), len(ix), floats(s.w), PASSES, floats(out))
            s.keys.append(key)
            protos.append(out)
        s.protos = np.array(protos)
        s.words = sorted(set(word))
        s.spread = s.spreads(x, word, list(zip(who, cal_time)))

    def distances(s, v, data):
        """Every template may adjust each finger a little to fit the recording, and pays for it."""
        out = np.zeros(len(data), np.float32)
        s.lib.compare_batch(floats(v), floats(data), len(data), floats(s.w), True, floats(out))
        return out.tolist()

    def costs(s, v):
        result = {}
        for (word, _), d in zip(s.keys, s.distances(v, s.protos)):
            if word not in result or d < result[word]:
                result[word] = d
        return [result[w] for w in s.words]

    def spreads(s, x, word, group):
        """How far recordings of one word usually are from each other across wearings; each wearing has one vote."""
        scales = {}
        for w, ix in groupby(range(len(x)), key=lambda i: word[i]):
            ix = list(ix)
            data, by_group = x[ix[0]:ix[-1] + 1], defaultdict(list)
            for i in ix:
                other = [d for d, j in zip(s.distances(x[i], data), ix) if group[j] != group[i]]
                if other:
                    by_group[group[i]].append(min(other))
            scales[w] = [median(v) for v in by_group.values()]
        prior = median(v for values in scales.values() for v in values)
        return {w: max((sum(v) + 3*prior)/(len(v) + 3), 1e-6) for w, v in scales.items()}


def train(r):
    """r: the cleaned training recordings, one row per recording, with word, who, cal_time and stamp."""
    order = np.lexsort((r["stamp"], r["who"], r["word"]))        # the order Astra's scripts use
    return Gallery(np.ascontiguousarray(r["x"][order]), *(r[k][order].tolist() for k in ("word", "who", "cal_time")))


def test(model, r):
    """r: the cleaned test recordings, nothing else. -> words, scores [recording, word] = minus the distance; how sure it is (minus the Joint score,
    the number Astra uses to reject movements that are none of the words)"""
    scores, sure = [], []
    for v in np.ascontiguousarray(r["x"]):
        costs = model.costs(v)
        best, rival = sorted(costs)[:2]
        scores.append([-c for c in costs])
        sure.append(-(best / model.spread[model.words[costs.index(best)]] * (best / rival if rival else 1.)))
    return model.words, np.array(scores), np.array(sure)
