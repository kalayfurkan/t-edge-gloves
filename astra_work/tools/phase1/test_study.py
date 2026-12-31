"""Phase 1B invariants. Artificial inputs below exercise math only, never metrics."""
import math
import unittest
from dataclasses import replace
from unittest.mock import patch

from matching import diagonal_weights
from protocols import development, checked_bytes
from signals import active_bounds, columns, encode, load_signal, relative, yaw_reference
from study_folds import REGIMES, study_folds, check
from study_match import GRID, SCORES, Gallery, Vector, prototype, score_rules
from study_check import roc95
from test_phase1 import reference


def method(name):
    return next(v for v in GRID if v.name == name)


class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev = development()
        cls.folds = study_folds(cls.dev)
        cls.raw = [load_signal(r) for r in cls.dev[:4]]
        cls.base = [method("DiagBand").vector(s) for s in cls.raw]

    def test_positive_allowlist(self):
        from protocols import allowed_takes
        self.assertEqual(allowed_takes(), frozenset(self.dev))
        with patch("pathlib.Path.read_bytes", side_effect=AssertionError("Unexpected file read")):
            # Verify rejection before any attempt to read a measurement.
            with self.assertRaises(ValueError):
                checked_bytes(replace(self.dev[0], take="unlisted"), "csv")

    def test_roles_and_unknown_labels(self):
        words = {r.word for r in self.dev}
        for regime in REGIMES:
            fs = [f for f in self.folds if f.protocol == regime]
            self.assertEqual(len(fs), 135)
            self.assertEqual(sum(r.word in f.unknown for f in fs for r in f.queries),348)
            for f in fs:
                self.assertFalse({r.word for r in f.gallery+f.calibration} & f.unknown)
            with self.assertRaises(ValueError):
                check(replace(fs[0], calibration=fs[0].queries), words)
        for f in self.folds:
            if f.protocol == "xsrc":
                self.assertNotIn(f.queries[0].who, {t.who for t in f.gallery+f.calibration})
            if f.protocol == "xtgt":
                self.assertNotIn(f.queries[0].who, {t.who for t in f.gallery})

    def test_yaw_preserves_vertical_and_is_sign_invariant(self):
        s = self.raw[0]
        z = (math.cos(.91), 0, 0, math.sin(.91))
        changed = [relative(z, tuple((-1)**i*x for x in q)) for i,q in enumerate(s.q)]
        a, info = encode(s, yaw_only=True, finger_trim=True)
        b, other = encode(replace(s,q=changed), yaw_only=True, finger_trim=True)
        self.assertEqual(info, other)
        self.assertLess(max(abs(x-y) for x,y in zip(a,b)), 1e-9)
        for q in (s.q[0], (.7071067811865476,0,.7071067811865476,0)):
            q2 = relative(yaw_reference(q), q)
            for u,v in zip(columns(q), columns(q2)):
                self.assertAlmostEqual(u[2], v[2])
        self.assertGreater(abs(a[7])+abs(a[10]), .001)

    def test_finger_only_and_transient(self):
        t = list(range(0,1000,8))
        q, acc = [(1.,0,0,0)]*len(t), [(0,0,0)]*len(t)
        volts = [(1.-.1*(240<=x<640),1.,1.,1.,1.) for x in t]
        self.assertEqual(active_bounds(t,q,acc), (0,t[-1],None))
        self.assertEqual(active_bounds(t,q,acc,volts,[.1]*5), (192,752,240))
        volts[6] = (1.,1.,.1,1.,1.)
        self.assertEqual(active_bounds(t,q,acc,volts,[.1]*5), (192,752,240))

    def test_historical_kernel_and_weights(self):
        from matching import Method
        g = Gallery(method("DiagBand"), self.dev[:4], self.base)
        expected = diagonal_weights(self.dev[:4], self.base, Method("test").weights())
        for x,y in zip(g.w, expected):
            self.assertAlmostEqual(x, y, places=5)
        plain = Gallery(method("Rot-med"), self.dev[:4], self.base)
        self.assertAlmostEqual(plain.distances(self.base[0])[0],
                               reference(self.base[0],plain.data[0],Method("test", radius=4, orientation=2)),
                               places=5)

    def test_affine_ridge_and_bounds(self):
        # Two constant trajectories have a diagonal optimal path. This
        # example activates the gain bound while leaving the offset interior.
        x = Vector(*(([1.]*5+[0.]*9)*32))
        y = Vector(*(([1.5]*5+[0.]*9)*32))
        g = Gallery(method("Affine"), self.dev[:1], [x])
        b = (.5-.3)/3
        expected = math.sqrt((.2-b)**2+.35*.3**2+2*b**2)
        self.assertAlmostEqual(g.distances(y)[0],expected,places=5)
        self.assertEqual(g.distances(x)[0],0.)

    def test_dba_projection_and_singleton(self):
        g = Gallery(method("DBA"), self.dev[:4], self.base)
        solo = prototype(self.dev[:1],self.base,g.w,5)
        self.assertEqual(list(solo),list(self.base[0]))
        self.assertEqual(len(g.keys),1)
        self.assertTrue(all(list(g.data[0]) != list(v) for v in self.base))
        for k in range(32):
            i = k*14+5
            a,b = g.data[0][i:i+3], g.data[0][i+3:i+6]
            a[0]+=1
            b[1]+=1
            self.assertAlmostEqual(math.hypot(*a),1.,places=5)
            self.assertAlmostEqual(math.hypot(*b),1.,places=5)
            self.assertAlmostEqual(sum(u*v for u,v in zip(a,b)),0.,places=5)

    def test_cohort_and_margin(self):
        scores = dict(zip(SCORES,score_rules({"a":1., "b":2., "c":4.}, "a", {"a":(.5,4.,2.)})))
        self.assertEqual(scores["ratio"],.5)
        self.assertAlmostEqual(scores["margin"],-1/3)
        self.assertEqual(scores["T"],-2.)
        self.assertEqual(scores["Z"],-1.5)
        self.assertEqual(scores["S"],-1.75)
        self.assertEqual(scores["joint"],1.)

    def test_matched_retention_ties(self):
        # 18/20 below the last tied block. Half of its step reaches 95%.
        def trial(score, unknown=False, twin=False):
            return dict(target="fuat", block=0, unknown=unknown, values=[score], twin=twin)
        part = [trial(i) for i in range(18)] + [trial(20),trial(20)]
        part += [trial(10,True),trial(20,True,True),trial(21,True)]
        self.assertEqual(roc95(part,0), (50.,16.6667,33.3333))
        self.assertEqual(roc95(part[::-1],0),roc95(part,0))


if __name__ == "__main__":
    unittest.main()
