"""Regression checks on the frozen development inventory and fit boundary."""
import unittest
from dataclasses import replace
from unittest.mock import patch

from harness import BASE,Fit,METHODS,Vector,guard,inner_roles,inventory,load_signal
from protocols import checked_bytes
from study_match import Gallery


class Phase2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev,cls.folds,_=inventory()
        cls.fold=min((f for f in cls.folds if f.protocol=="own"),key=lambda f:len(f.gallery))
        cls.vectors={r.index:BASE.vector(load_signal(r)) for r in cls.fold.gallery+cls.fold.queries}
        # A held-out probe, never passed to fit.
        cls.query=cls.vectors[cls.fold.queries[0].index]

    def test_all_roles_and_inner_pseudo_classes(self):
        self.assertEqual(len(self.folds),647)
        seen=set()
        for f in self.folds:
            guard(f)
            self.assertFalse(f.unknown & {r.word for r in f.gallery+f.calibration})
            if f.protocol in ("cross0","xsrc"):
                self.assertTrue(all(r.who!=f.queries[0].who for r in f.gallery+f.calibration))
            if f.protocol=="xtgt":
                self.assertTrue(all(r.who!=f.queries[0].who for r in f.gallery))
            if f.gallery in seen:
                continue
            seen.add(f.gallery)
            roles=inner_roles(f.gallery)
            words=sorted({r.word for r in f.gallery})
            for j,part in enumerate(roles):
                train=[t for t,s in zip(f.gallery,part) if s==1]
                valid=[t for t,s in zip(f.gallery,part) if s==2]
                self.assertFalse({t.group for t in train}&{t.group for t in valid})
                self.assertFalse(set(words[j::4]) & {r.word for r in train})
                self.assertFalse(f.unknown & {r.word for r in train+valid})
                self.assertFalse({r.group for r in f.queries+f.calibration}&
                                 {r.group for r in train+valid})
            self.assertTrue(all(column.count(2)==1 for column in zip(*roles)))
        self.assertEqual(len(seen),327)

    def test_reject_bad_outer_before_any_fit(self):
        f=self.fold
        u=next(t for t in self.dev if t.word in f.unknown and t.group in {r.group for r in f.gallery})
        invalid=(replace(f,gallery=f.gallery+(f.queries[0],)),
                 replace(f,gallery=f.gallery+(f.calibration[0],)),
                 replace(f,gallery=f.gallery+(u,)),
                 replace(f,unknown=f.unknown|{f.calibration[0].word}))
        with patch("harness.engine",side_effect=AssertionError("Leak reached native trainer")):
            for fold in invalid:
                with self.assertRaises(ValueError):
                    Fit(fold,{})

    def test_no_unlisted_signal_reads(self):
        with patch("pathlib.Path.read_bytes",side_effect=AssertionError("Read attempted")):
            with self.assertRaises(ValueError):
                checked_bytes(replace(self.dev[0],take="not_in_manifest"),"csv")

    def test_all_components_invariant_to_omitted_inputs(self):
        f=self.fold
        only={t.index:self.vectors[t.index] for t in f.gallery}
        # The full training graph must work with every non-gallery input missing.
        # Poison their replacement values and permute the outer evaluation order.
        poison=Vector(*([float("nan")]*len(self.query)))
        altered={t.index:only.get(t.index,poison) for t in self.dev}
        scrambled=replace(f,queries=tuple(reversed(f.queries)),calibration=tuple(reversed(f.calibration)))
        with Fit(f,only) as a, Fit(scrambled,altered) as b:
            self.assertEqual(a.info,b.info)
            self.assertEqual(a.roles,b.roles)
            self.assertEqual(a.predict(self.query),b.predict(self.query))
            self.assertGreater(a.info["pairs"],0)
            self.assertTrue(0<a.info["inner_known"]<len(f.gallery))

    def test_individual_inference_and_baseline(self):
        f=self.fold
        frozen=Gallery(BASE,f.gallery,self.vectors)
        frozen.cohorts(self.vectors)
        with Fit(f,self.vectors) as model:
            for t in f.queries[:4]:
                query=self.vectors[t.index]
                pred,top=model.predict(query)
                self.assertEqual(len(top),5)
                label,scores=frozen.infer(query)
                self.assertEqual(label,top[0])
                self.assertAlmostEqual(pred[0][1],scores[8],places=5)
                for index,name in enumerate(METHODS):
                    solo=model.predict(query,index)[0][0]
                    self.assertEqual(solo,pred[index],name)
                    if name in ("Judge","Hybrid"):
                        self.assertIn(solo[0],top)
                    if name.startswith(("Verify","Neighbor")):
                        self.assertEqual(solo[0],pred[METHODS.index("Fusion")][0])
                    self.assertNotIn(solo[0],f.unknown)


if __name__=="__main__":
    unittest.main()
