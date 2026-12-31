"""Offline split, feature and kernel regression tests on development takes."""

import csv
import io
import math
import unittest
from collections import Counter
from dataclasses import replace

from matching import FOLLOW_UP, METHODS, Bank, Float, Matcher, cutoff, indices
from protocols import LOCKED, build_folds, checked_bytes, development
from signals import LENGTH, encode, load_signal, relative


def reference(a, b, method):
    """Independent full-matrix recurrence in double precision."""
    weights = method.weights()
    dim = len(weights)
    def inner(x, y):
        return sum(u*v*weights[i % dim] for i, (u, v) in enumerate(zip(x, y)))
    if method.radius < 0:
        return 1 - inner(a, b) / math.sqrt(inner(a, a) * inner(b, b))
    mat = [[math.inf]*(LENGTH+1) for _ in range(LENGTH+1)]
    mat[0][0] = 0
    for i in range(1, LENGTH+1):
        for j in range(1, LENGTH+1):
            if abs(i-j) > method.radius:
                continue
            c = sum(w*(a[(i-1)*dim+k]-b[(j-1)*dim+k])**2 for k, w in enumerate(weights))
            mat[i][j] = c + min(mat[i-1][j-1], mat[i][j-1]+method.penalty,
                               mat[i-1][j]+method.penalty)
    return math.sqrt(mat[-1][-1]/LENGTH)


class Phase1Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev = development()
        cls.folds = build_folds(cls.dev)
        cls.signals = [load_signal(r) for r in cls.dev[:3]]

    def test_protocols(self):
        self.assertEqual(len(self.dev), 348)
        self.assertEqual(len({r.group for r in self.dev}), 27)
        self.assertFalse({r.group for r in self.dev} & LOCKED)
        self.assertEqual(Counter(f.protocol for f in self.folds),
                         dict(same=27, cross0=27, cross1=27, cross2=26, open=135))
        for f in self.folds:
            if f.protocol.startswith("cross"):
                self.assertEqual({r for r in f.gallery if r.who != f.queries[0].who},
                                 {r for r in self.dev if r.who != f.queries[0].who})
            if f.protocol == "open":
                self.assertEqual({r.word for r in f.gallery} | f.unknown,
                                 {r.word for r in self.dev})

    def test_leakage_fails_closed(self):
        f = next(f for f in self.folds if f.protocol == "open")
        words = {r.word for r in self.dev}
        with self.assertRaises(ValueError):
            replace(f, calibration=f.calibration+f.queries[:1]).check(words)
        with self.assertRaises(ValueError):
            replace(f, unknown=f.unknown | {f.gallery[0].word}).check(words)
        who, when = sorted(LOCKED)[0]
        with self.assertRaises(ValueError):
            checked_bytes(replace(self.dev[0], who=who, cal_time=when), "csv")

    def test_sign_and_yaw(self):
        s = self.signals[0]
        z = (math.cos(.7), 0, 0, math.sin(.7))
        changed = [relative(z, tuple((-1)**i * x for x in q)) for i, q in enumerate(s.q)]
        a, run_a = encode(s)
        b, run_b = encode(replace(s, q=changed))
        self.assertEqual(run_a, run_b)
        self.assertLess(max(abs(x-y) for x, y in zip(a, b)), 1e-10)

    def test_final_voltage_and_bad_start(self):
        s = self.signals[0]
        rows = list(csv.DictReader(io.StringIO(checked_bytes(self.dev[0], "csv").decode())))
        a, _ = encode(s, baseline="open")
        for i in range(5):
            span = max(.05, s.opened[i]-s.closed[i])
            self.assertAlmostEqual(a[-14+i], (s.opened[i]-float(rows[-1][f"m{i}"]))/span, places=4)
        r = next(t for t in self.dev if t.take.endswith("yes_furkan_20261229_215629"))
        self.assertTrue(encode(load_signal(r))[1][-1])

    def test_reference_distances(self):
        for method in METHODS + FOLLOW_UP:
            bank = Bank(method, self.signals)
            weights = (Float * method.dim)(*method.weights())
            d = bank.distances(bank.rows[0], indices(self.dev[:3]), weights)
            self.assertAlmostEqual(d[0], 0, places=5)
            self.assertAlmostEqual(d[2], reference(bank.rows[0], bank.rows[2], method), places=5)
            self.assertAlmostEqual(d[2], bank.distances(bank.rows[2], indices(self.dev[:1]),
                                                       weights)[0], places=5)

    def test_medoid_and_cutoff(self):
        m = next(m for m in METHODS if m.name == "Band-med")
        matcher = Matcher(Bank(m, self.signals), self.dev[:3])
        self.assertEqual(len(matcher.gallery), 1)
        costs = [sum(reference(x, y, m) for y in matcher.bank.rows) for x in matcher.bank.rows]
        self.assertEqual(matcher.gallery[0].index, costs.index(min(costs)))
        self.assertEqual(cutoff(range(1, 41)), 38)
        self.assertEqual(cutoff(range(1, 42)), 39)

    def test_ratio_uses_different_word(self):
        method = next(m for m in FOLLOW_UP if m.ratio)
        bank = Bank(method, self.signals)
        # The only competing label is the last member, even if the two
        # nearest templates have the same label.
        gallery = (*self.dev[:2], replace(self.dev[2], word="rival"))
        matcher = Matcher(bank, gallery)
        q = bank.vector(*method.features(load_signal(self.dev[4])))
        d = bank.distances(q, matcher.ids, matcher.weights)
        self.assertAlmostEqual(matcher.classify(q)[1], min(d)/max(min(d[:2]), d[2]))


if __name__ == "__main__":
    unittest.main()
