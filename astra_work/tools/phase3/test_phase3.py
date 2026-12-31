import csv
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request,urlopen

import final_exam as exam
from runtime import HERE, ROOT, BASE, decode
sys.path.insert(0,str(HERE.parent))
import sign_server
from phase3.live import partition
from protocols import development
from study_folds import TWINS
from report import read


class ExamTests(unittest.TestCase):
    def test_exam_cannot_repeat(self):
        with patch.object(exam,"verify",side_effect=AssertionError("Repeat attempted")):
            with self.assertRaisesRegex(ValueError,"Exam logged"):
                exam.run()

    def test_role_provenance_and_decisions(self):
        dev=development()
        sealed={r["take"]:r for r in read("inventory")}
        self.assertEqual(len(sealed),166)
        self.assertFalse({r.group for r in dev}&{(r["who"],r["cal_time"]) for r in sealed.values()})
        frozen=read("enrollment")
        self.assertEqual(len(frozen),100)
        for j,(who,p,b,g,c,u) in enumerate(exam.plans(dev)):
            for record in frozen[2*j:2*j+2]:
                self.assertEqual(record["gallery"]," ".join(str(t.index) for t in g))
                self.assertEqual(record["calibration"]," ".join(str(t.index) for t in c))
                self.assertFalse({t.group for t in g}&{t.group for t in c})
                self.assertFalse(set(u)&{t.word for t in g+c})
        seen=set()
        for r in read("trials"):
            f=frozen[int(r["case"])]
            t=sealed[r["take"]]
            self.assertEqual((r["target"],r["benchmark"],r["word"]),(t["who"],t["benchmark"],t["word"]))
            self.assertEqual(f["target"],r["target"])
            self.assertNotIn(r["pred"],f["unknown_words"].split())
            self.assertEqual(bool(int(r["twin"])),frozenset((r["word"],r["pred"])) in TWINS)
            self.assertEqual(f["threshold"],r["threshold"])
            self.assertEqual(int(r["accepted"]),not f["threshold"] or float(r["score"])<=float(f["threshold"]))
            seen.add((r["case"],r["take"]))
        self.assertEqual(len(seen),8300)

    def test_live_encoder_matches_frozen(self):
        dev=development()
        regime,refs,cal=partition(dev)
        self.assertEqual(regime,"pool")
        self.assertFalse({t.group for t in refs}&{t.group for t in cal})
        for t in dev[::17]:
            path=ROOT/"recordings"/t.take
            signal=decode(path.with_suffix(".csv").read_bytes(),json.loads(path.with_suffix(".json").read_bytes()))
            self.assertEqual(bytes(BASE.vector(exam.load_signal(t))),bytes(BASE.vector(signal)))


class RecorderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp=tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root=Path(tmp.name)
        folder=cls.root/"recordings"
        cls.row=development()[0]
        cls.word,stem=cls.row.take.split("/")
        cls.name=stem+".csv"
        cls.query={"word":cls.word,"name":cls.name}
        # Simulate a new wearing on a temporary copy, preserving production data.
        omitted={t.take for t in development() if t.group==cls.row.group}
        shutil.copytree(ROOT/"recordings",folder,ignore=lambda p,names:
            [n for n in names if Path(p).name+"/"+Path(n).stem in omitted])
        for key,value in (("ROOT",cls.root),("REC",folder),("SIGNS",cls.root/"no-browser")):
            change=patch.object(sign_server,key,value)
            change.start()
            cls.addClassCleanup(change.stop)
        server=sign_server.ThreadingHTTPServer(("127.0.0.1",0),sign_server.Handler)
        cls.addClassCleanup(server.server_close)
        cls.url="http://127.0.0.1:"+str(server.server_port)
        threading.Thread(target=server.serve_forever,daemon=True).start()
        cls.addClassCleanup(server.shutdown)
        cls.app=sign_server.recognizer(server)
        cls.addClassCleanup(cls.app.close)
        cls.app.warm()

    def post(self,path,data):
        req=Request(self.url+"/api/"+path,data=json.dumps(data).encode(),headers={"Content-Type":"application/json"})
        with urlopen(req,timeout=60) as r:
            return json.load(r)

    def test_saved_take_and_ui(self):
        raw=ROOT/"recordings"/self.word/self.name
        meta=json.loads(raw.with_suffix(".json").read_bytes())
        n=len(self.app.files)
        self.post("save",dict(**self.query,csv=raw.read_text(),meta=meta))
        result=self.post("classify",self.query)
        print("Saved take response",result)
        self.assertTrue(result["cache_hit"])
        self.assertEqual(result["policy"],"Quarter")
        self.assertEqual(result["gallery_size"],n)
        self.assertEqual(result["accepted"],result["score"]<=result["threshold"])
        self.assertEqual(len(result["top5"]),5)
        self.assertEqual(result["predicted_word"],result["top5"][0]["word"])
        self.assertGreater(result["inference_ms"],0)
        probabilities=[r["probability"] for r in result["top5"]]
        self.assertEqual(probabilities,sorted(probabilities,reverse=True))
        self.assertLessEqual(sum(probabilities),1.00001)
        key,fit=next(reversed(self.app.models.items()))
        self.assertFalse(any(t.group==self.row.group for t in key))
        v=self.app.files[self.row.take][2]
        self.assertEqual((result["predicted_word"],result["score"]),fit.model.score(v))
        subprocess.run(["node",str(HERE/"test_recorder.js"),self.url,self.word,self.name],check=True,timeout=45)
        # Changes to other wearings force refitting. Repeated requests hit the new fit.
        other=next(t for t in key if t.word!=self.word)
        self.post("delete",{"word":other.word,"name":Path(other.take).name+".csv"})
        changed=self.post("classify",self.query)
        self.assertFalse(changed["cache_hit"])
        self.assertEqual(changed["gallery_size"],n-1)
        self.assertTrue(self.post("classify",self.query)["cache_hit"])

    def test_invalid_requests(self):
        for data,code in [({},400),([],400),(dict(self.query,word=".."),400),
                          (dict(self.query,name="x.json"),400),
                          (dict(self.query,name="absent_20261230_000000.csv"),404)]:
            with self.assertRaises(HTTPError) as error:
                self.post("classify",data)
            self.assertEqual(error.exception.code,code)


if __name__=="__main__":
    unittest.main()
