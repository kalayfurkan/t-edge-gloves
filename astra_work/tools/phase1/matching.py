"""Fixed gallery transformations and nearest-template inference."""

import ctypes as ct
import math
import os
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from signals import LENGTH, CHANNELS, encode

Float, Int = ct.c_float, ct.c_int


@lru_cache(maxsize=1)
def kernel():
    here = Path(__file__).resolve().parent
    cache = here / "__pycache__"
    cache.mkdir(exist_ok=True)
    win = sys.platform == "win32"
    lib = cache / ("distances.dll" if win else "distances.so")
    flags = ["-static-libgcc", "-static-libstdc++"] if win else ["-fPIC"]
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-O3", "-ffp-contract=off",
                    "-shared", *flags, str(here / "distance.cpp"), "-o", str(lib)], check=True)
    run = ct.CDLL(str(lib)).distances
    fp = ct.POINTER(Float)
    run.argtypes = [fp, fp, ct.POINTER(Int), Int, fp, Int, Int, Float, fp]
    run.restype = None
    return run


@dataclass(frozen=True)
class Method:
    name: str
    baseline: str = "rest"
    trim: bool = True
    k: int = 1
    diagonal: bool = False
    radius: int = 0              # -1 cosine, 0 fixed, positive DTW
    penalty: float = 0
    velocity: bool = False
    finger: float = 1
    middle: float = 1
    orientation: float = 1
    acceleration: float = 1
    medoid: bool = False
    ratio: bool = False

    @property
    def dim(self):
        return CHANNELS * (2 if self.velocity else 1)

    def features(self, signal):
        return encode(signal, self.baseline, self.trim, self.velocity)[0]

    def weights(self):
        weights = [self.finger / 5] * 5 + [self.orientation / 6] * 6 + [self.acceleration / 3] * 3
        weights[2] *= self.middle
        return weights * (2 if self.velocity else 1)


METHODS = (
    Method("Open", baseline="open"),
    Method("Fraction", baseline="fraction"),
    Method("Untrimmed", trim=False),
    Method("L2"),
    Method("3-NN", k=3),
    Method("Cosine", radius=-1),
    Method("Diagonal", diagonal=True),
    Method("Full", radius=LENGTH-1),
    Method("Band", radius=4),
    Method("Penalty", radius=4, penalty=.05),
    Method("Velocity", radius=4, velocity=True),
    Method("Middle", radius=4, middle=.25),
    Method("Bend", radius=4, finger=2),
    Method("Rotation", radius=4, orientation=2),
    Method("Accel", radius=4, acceleration=2),
    Method("NoAccel", radius=4, acceleration=0),
    Method("L2-med", medoid=True),
    Method("Band-med", radius=4, medoid=True),
)

# Exploratory comparisons after the initial 18 rows. Keep those rows unchanged.
FOLLOW_UP = (
    Method("Rot-ratio", radius=4, orientation=2, ratio=True),
    Method("Rot-med", radius=4, orientation=2, medoid=True),
    Method("DiagBand", radius=4, diagonal=True),
)


def diagonal_weights(gallery, features, base):
    """Pool within-word residual variance by channel, with a 20% identity shrinkage."""
    groups = defaultdict(list)
    for r in gallery:
        groups[r.word].append(features[r.index])
    residual = [0.] * len(base)
    dof = 0
    for rows in groups.values():
        if len(rows) < 2:
            continue
        dof += (len(rows) - 1) * LENGTH
        for j, values in enumerate(zip(*rows)):
            mean = sum(values) / len(rows)
            residual[j % len(base)] += sum((x-mean)**2 for x in values)
    if not dof or not sum(residual):
        return base
    pooled = sum(residual) / (len(base)*dof)
    return [w / (.2 + .8*v/(dof*pooled)) for w, v in zip(base, residual)]


class Bank:
    """Each stored feature vector is computed independently of all other takes."""

    def __init__(self, method, signals):
        self.method = method
        self.run = kernel()
        self.vector = Float * (method.dim * LENGTH)
        self.rows = (self.vector * len(signals))()
        for i, signal in enumerate(signals):
            self.rows[i][:] = method.features(signal)

    def distances(self, vector, indices, weights):
        m = self.method
        result = (Float * len(indices))()
        self.run(vector, self.rows[0], indices, len(indices), weights, m.dim,
                 m.radius, m.penalty, result)
        return result


def indices(rows):
    return (Int * len(rows))(*(r.index for r in rows))


class Matcher:
    def __init__(self, bank, gallery):
        self.bank = bank
        m = bank.method
        w = m.weights()
        if m.diagonal:
            w = diagonal_weights(gallery, bank.rows, w)
        self.weights = (Float * len(w))(*w)
        if m.medoid:
            groups = defaultdict(list)
            for r in gallery:
                groups[r.who, r.word].append(r)
            gallery = [self.medoid(group) for group in groups.values()]
        self.gallery = gallery
        self.ids = indices(gallery)

    def medoid(self, group):
        ids = indices(group)
        def cost(r):
            return sum(self.bank.distances(self.bank.rows[r.index], ids, self.weights)), r.take
        return min(group, key=cost)

    def classify(self, vector):
        values = self.bank.distances(vector, self.ids, self.weights)
        best = min(range(len(values)), key=values.__getitem__)
        prediction = self.gallery[best].word
        if self.bank.method.ratio:
            rival = min(x for r, x in zip(self.gallery, values) if r.word != prediction)
            return prediction, values[best] / rival if rival else 1.
        if self.bank.method.k == 3:
            top = sorted(range(len(values)), key=values.__getitem__)[:3]
            words = [self.gallery[i].word for i in top]
            prediction = max(words, key=words.count)  # nearest breaks ties
        return prediction, values[best]

    def infer(self, signal):
        return self.classify(self.bank.vector(*self.bank.method.features(signal)))


def cutoff(distances):
    return sorted(distances)[math.ceil(.95 * len(distances))-1]
