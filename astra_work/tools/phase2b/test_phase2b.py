import unittest
from dataclasses import replace
from unittest.mock import patch

from study_b import (BASE,Fit,METHODS,Vector,guard,inventory,load_signal,roles_for)
from champion import MODE,decide,verify
from calibrate import POLICIES,cutoff
from protocols import checked_bytes
from report_b import storage


class Phase2B(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev,cls.folds,_=inventory()
        cls.mix=next(f for f in cls.folds if f.protocol=="pool")
        cls.single=min((f for f in cls.folds if f.protocol=="own"),key=lambda f:len(f.gallery))
        cls.vectors={r.index:BASE.vector(load_signal(r)) for r in cls.dev}

    def test_all_role_boundaries(self):
        fits=set()
        for f in self.folds:
            guard(f)
            if f.gallery in fits:
                continue
            fits.add(f.gallery)
            roles=roles_for(f.gallery)
            words=sorted({t.word for t in f.gallery})
            self.assertEqual(len(roles),6 if f.protocol=="pool" else 4)
            self.assertTrue(all(col.count(2)==1 for col in zip(*roles[:4])))
            for j,mask in enumerate(roles):
                train=[t for t,k in zip(f.gallery,mask) if k==1]
                probes=[t for t,k in zip(f.gallery,mask) if k==2]
                self.assertTrue(train and probes)
                self.assertFalse({t.group for t in train}&{t.group for t in probes})
                self.assertFalse({t.word for t in train}&set(words[j%4::4]))
                self.assertFalse({t.word for t in train+probes+list(f.calibration)}&f.unknown)
                if j>=4:
                    self.assertFalse({t.who for t in train}&{t.who for t in probes})
        self.assertEqual(len(fits),327)

    def test_sealed_and_contaminated_inputs_blocked(self):
        f=self.mix
        with patch("pathlib.Path.read_bytes",side_effect=AssertionError("Unexpected read")):
            with self.assertRaises(ValueError):
                checked_bytes(replace(self.dev[0],take="unlisted"),"csv")
        for bad in (replace(f,gallery=f.gallery+f.queries[:1]),
                    replace(f,gallery=f.gallery+f.calibration[:1]),
                    replace(f,unknown=f.unknown|{f.gallery[0].word})):
            with self.assertRaises(ValueError):
                Fit(bad,{})

    def test_gallery_only_and_packed_parity(self):
        f=self.mix
        valid={t.index:self.vectors[t.index] for t in f.gallery}
        poison=Vector(*([float("nan")]*448))
        dirty={r.index:valid.get(r.index,poison) for r in self.dev}
        with Fit(f,valid) as a, Fit(f,dirty) as b:
            self.assertEqual(a.info,b.info)
            self.assertEqual(a.info["small16"],storage(16,40,int(a.info["prototypes"]),384))
            for t in f.queries[:3]:
                q=self.vectors[t.index]
                results=a.predict(q)
                self.assertEqual(results,b.predict(q))
                for j in range(len(METHODS)):
                    self.assertEqual(results[j],a.predict(q,j)[0])
                    self.assertNotIn(results[j][0],f.unknown)
                self.assertEqual(results[0][0],results[-1][0])

    def test_enrollment_does_not_use_probes(self):
        f=self.single
        with Fit(f,self.vectors) as model:
            cal=[self.vectors[t.index] for t in f.calibration]
            q=[self.vectors[t.index] for t in f.queries]
            full=decide(model,"own",cal,q)
            self.assertEqual(full,list(reversed(decide(model,"own",cal,reversed(q)))))
            self.assertEqual(full[0],decide(model,"own",cal,q[:1])[0])
            self.assertEqual(full[0][:2],model.predict(q[0],MODE)[0])
            with self.assertRaises(ValueError):
                decide(model,"own",[],q)

    def test_ranks_and_conservative_interpolation(self):
        for n in range(20,48):
            x=list(range(1,n+1))
            self.assertEqual(cutoff(x,"Legacy"),n-n//20)
            self.assertEqual(cutoff(x,"Rank"),min(n,n+1-(n+1)//20))
        self.assertEqual(cutoff(range(1,41),"Half"),39.5)
        for policy in POLICIES:
            self.assertEqual(cutoff([3]*27,policy,{90:3,95:3,99:3}),3)
        self.assertEqual(cutoff(range(1,21),"Quarter",{95:12,99:28}),17)
        self.assertEqual(cutoff(range(1,21),"Mid",{95:12,99:28}),20)
        self.assertEqual(cutoff(range(1,21),"Floor99",{99:28}),28)
        self.assertEqual(cutoff(range(1,21),"Pad0.25"),22.5)

    def test_manifest(self):
        self.assertEqual(verify()["model"],METHODS[MODE])


if __name__=="__main__":
    unittest.main()
