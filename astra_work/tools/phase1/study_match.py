"""Phase 1B gallery fitting and inference. No query labels enter scoring."""

import ctypes as ct
import math
import os
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from statistics import median

from signals import LENGTH, CHANNELS, encode

Float, Int = ct.c_float, ct.c_int
Vector = Float * (LENGTH*CHANNELS)
Weights = Float * CHANNELS


@lru_cache(maxsize=1)
def native():
    base = Path(__file__).resolve().parent
    cache = base / "__pycache__"
    cache.mkdir(exist_ok=True)
    win = sys.platform == "win32"
    # Windows locks loaded DLLs. Timing and tests can run alongside a study.
    path = cache / (f"study-{os.getpid()}.dll" if win else "study.so")
    flags = ["-static-libgcc", "-static-libstdc++"] if win else ["-fPIC"]
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-O3", "-ffp-contract=off",
                    "-shared", *flags, str(base/"study_dtw.cpp"), "-o", str(path)], check=True)
    lib = ct.CDLL(str(path))
    fp = ct.POINTER(Float)
    lib.compare_batch.argtypes = [fp, fp, Int, fp, Int, fp]
    lib.prototype.argtypes = [fp, Int, fp, Int, fp]
    lib.fit_diagonal.argtypes = [fp, ct.POINTER(Int), Int, fp]
    lib.compare_batch.restype = lib.prototype.restype = lib.fit_diagonal.restype = None
    return lib


@dataclass(frozen=True)
class Variant:
    name: str
    yaw: bool = False
    fingers: bool = False
    soft: bool = False
    affine: bool = False
    reduction: str = "all"
    rotation: bool = False
    rejection: bool = False

    @property
    def encoding(self):
        return self.yaw, self.fingers, self.soft

    def vector(self, signal):
        xs, _ = encode(signal, yaw_only=self.yaw, finger_trim=self.fingers, soft=self.soft)
        return Vector(*xs)


GRID = (
    Variant("DiagBand", rejection=True),
    Variant("Yaw", yaw=True),
    Variant("Fingers", fingers=True),
    Variant("Both", yaw=True, fingers=True),
    Variant("Soft", soft=True),
    Variant("Affine", affine=True),
    Variant("SoftAffine", soft=True, affine=True, rejection=True),
    Variant("BothScale", yaw=True, fingers=True, soft=True, affine=True),
    Variant("Rot-med", rotation=True, reduction="medoid"),
    Variant("Rot-DBA", rotation=True, reduction="dba"),
    Variant("Diag-med", reduction="medoid"),
    Variant("DBA", reduction="dba", rejection=True),
    Variant("DBA-Scale", reduction="dba", soft=True, affine=True, rejection=True),
    Variant("DBA-All", reduction="dba", yaw=True, fingers=True, soft=True, affine=True),
)


def block(rows, vectors):
    return (Vector * len(rows))(*(vectors[r.index] for r in rows))


def fit_weights(gallery, vectors, rotation):
    if rotation:
        return Weights(*([.2]*5 + [2/6]*6 + [1/3]*3))
    ordered = sorted(gallery, key=lambda r: r.word)
    sizes = [len(list(group)) for _, group in groupby(ordered, key=lambda r: r.word)]
    w = Weights()
    native().fit_diagonal(block(ordered, vectors)[0], (Int*len(sizes))(*sizes), len(sizes), w)
    return w


def prototype(rows, vectors, weights, passes):
    data = block(sorted(rows, key=lambda r: r.take), vectors)
    v = Vector()
    native().prototype(data[0], len(data), weights, passes, v)
    return v


def moments(values):
    n = len(values)
    mu = sum(values)/n
    sd = math.sqrt(max(1e-12, sum(x*x for x in values)/n - mu*mu))
    return mu, sd


SCORES = ("distance", "spread", "Z", "T", "S", "ratio", "margin", "gap", "joint", "Sgap")


def score_rules(costs, prediction, params):
    """All scores are lower-is-better. Prediction remains raw nearest class."""
    d = costs[prediction]
    impostors = [v for w, v in costs.items() if w != prediction]
    rival = min(impostors)
    mu, sd = moments(impostors)
    sigma, zmu, zsd = params[prediction]
    z, t = (d-zmu)/zsd, (d-mu)/sd
    s = (z+t)/2
    ratio = d/rival if rival else 1.
    gap = (d-rival)/sd
    return (d, d/sigma, z, t, s, ratio, (ratio-1)/(ratio+1), gap, d/sigma*ratio, s+gap)


class Gallery:
    def __init__(self, variant, rows, vectors):
        self.variant = variant
        self.refs = rows
        self.w = fit_weights(rows, vectors, variant.rotation)
        self.compare = native().compare_batch
        if variant.reduction == "all":
            self.data = block(rows, vectors)
            self.keys = [(r.who, r.word) for r in rows]
        else:
            groups = defaultdict(list)
            for r in rows:
                groups[r.who, r.word].append(r)
            self.keys = list(groups)
            passes = 5 if variant.reduction == "dba" else 0
            self.data = (Vector * len(groups))(*(prototype(g, vectors, self.w, passes)
                                                 for g in groups.values()))
        self.words = [word for _, word in self.keys]
        self.params = None

    def distances(self, v, data=None):
        if data is None:
            data = self.data
        out = (Float * len(data))()
        self.compare(v, data[0], len(data), self.w, self.variant.affine, out)
        return out

    def costs(self, v):
        result = {}
        for word, d in zip(self.words, self.distances(v)):
            if word not in result or d < result[word]:
                result[word] = d
        return result

    def support_predictions(self, v, target):
        """Use one prototype per signer. No query information selects the support."""
        own, source = {}, {}
        for (who, word), d in zip(self.keys, self.distances(v)):
            (own if who == target else source)[word] = d
        if len(source)+len(own) != len(self.keys):
            raise ValueError("Support fusion requires one prototype per signer and word")
        target_first = {w: own.get(w, d) for w, d in source.items()}
        mix = {w: .7*target_first[w]+.3*d for w, d in source.items()}
        return min(target_first, key=target_first.get), min(mix, key=mix.get)

    def cohorts(self, vectors):
        # For local dispersion, give each wearing one vote. Always exclude
        # self and all same-wearing neighbors, even for repeated takes.
        by_word = defaultdict(list)
        impostors = defaultdict(list)
        for r in self.refs:
            by_word[r.word].append(r)
            for w, d in self.costs(vectors[r.index]).items():
                if w != r.word:
                    impostors[w].append(d)
        scales = {}
        for w, rows in by_word.items():
            data = block(rows, vectors)
            by_group = defaultdict(list)
            for r in rows:
                ds = self.distances(vectors[r.index], data)
                other = [d for d, t in zip(ds, rows) if t.group != r.group]
                if other:
                    by_group[r.group].append(min(other))
            scales[w] = [median(x) for x in by_group.values()]
        prior = median(v for values in scales.values() for v in values)
        self.params = {}
        for w, values in scales.items():
            spread = (sum(values)+3*prior)/(len(values)+3)
            self.params[w] = max(spread, 1e-6), *moments(impostors[w])

    def infer(self, v):
        costs = self.costs(v)
        label = min(costs, key=costs.get)
        if self.params is None:
            return label, (costs[label],)
        return label, score_rules(costs, label, self.params)
