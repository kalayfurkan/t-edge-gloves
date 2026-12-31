"""Shared adapter for the frozen encoder and C++17 training ABI."""
import csv
import ctypes as ct
import io
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "phase2b"))
from study_b import AUDIT, BASE, ROOT, Fit, Vector, engine, inner_roles
from champion import MODE, POLICY
from calibrate import cutoff
from signals import Signal


def decode(raw, meta):
    """Same fields, time origin and units as phase1.signals.load_signal."""
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    times = [int(r["t_ms"]) for r in rows]
    if len(rows) < 2 or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("Expected increasing timestamps")
    def numbers(xs):
        values = tuple(map(float, xs))
        if not all(math.isfinite(x) for x in values):
            raise ValueError("Non-finite measurement")
        return values
    def series(names):
        return [numbers(r[k] for k in names) for r in rows]
    opened, closed = (numbers(meta[k]) for k in ("v_open", "v_closed"))
    if len(opened) != 5 or len(closed) != 5:
        raise ValueError("Missing finger calibration")
    q = series(("qw", "qx", "qy", "qz"))
    if any(math.hypot(*x) < 1e-8 for x in q):
        raise ValueError("Invalid IMU orientation")
    return Signal([t-times[0] for t in times], series([f"v{i}" for i in range(5)]),
                  q, series(("ax", "ay", "az")), opened, closed)


class Champion(Fit):
    """No query or calibration role in this ABI. Caller enforces gallery provenance."""
    def __init__(self, gallery, vectors, lib=None):
        self.words = sorted({t.word for t in gallery})
        groups = sorted({t.group for t in gallery})
        signers = sorted({t.who for t in gallery})
        self.roles = inner_roles(gallery)
        meta = ([self.words.index(t.word) for t in gallery]
                + [signers.index(t.who) for t in gallery]
                + [groups.index(t.group) for t in gallery] + [t.index for t in gallery])
        n = len(gallery)
        data = (Vector*n)(*(vectors[t.index] for t in gallery))
        audit = (ct.c_float*len(AUDIT))()
        self.lib = lib or engine()
        self.ptr = self.lib.fit_model(data[0], n, (ct.c_int*(4*n))(*meta),
                                      (ct.c_int*(4*n))(*sum(self.roles, [])), 4, audit)
        if not self.ptr:
            raise ValueError(self.lib.failure().decode())
        self.info = dict(zip(AUDIT, audit))

    def score(self, vector):
        return self.predict(vector, MODE)[0]

    def limit(self, regime, scores):
        return cutoff(scores, POLICY[regime], {k:self.info["Relative"+str(k)] for k in (90,95,99)})
