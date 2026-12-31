"""Recorder enrollment only. Never used by the one-time exam."""
import ctypes as ct
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import threading
import stat
from collections import OrderedDict
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from time import perf_counter

from .runtime import BASE, HERE, MODE, POLICY, ROOT, Champion, decode
from champion import verify
from harness import Result
from protocols import CALIBRATION, Take
from study_folds import EXTRA


@lru_cache(maxsize=1)
def library():
    verify()
    src = HERE/"ranking.cpp"
    build = ROOT/"build/phase3"
    build.mkdir(parents=True, exist_ok=True)
    win = sys.platform=="win32"
    compiler = os.environ.get("CXX","g++")
    sha = hashlib.sha256(src.read_bytes()+(ROOT/"docs/PHASE2_CHAMPION.json").read_bytes()
                         + (compiler+platform.machine()).encode()).hexdigest()[:20]
    binary = build/("rank-"+sha+(".dll" if win else ".so"))
    if not binary.exists():
        tmp = binary.with_suffix(f".{os.getpid()}.tmp")
        try:
            subprocess.run([compiler,"-std=c++17","-O3","-ffp-contract=off","-shared",
                            "-static" if win else "-fPIC",str(src),"-o",str(tmp)],check=True)
            if not binary.exists():
                tmp.replace(binary)
        except (OSError,subprocess.CalledProcessError) as exc:
            raise RuntimeError("Recognition requires a working C++17 compiler (g++).") from exc
        finally:
            tmp.unlink(missing_ok=True)
    lib = ct.CDLL(str(binary))
    fp, ip = ct.POINTER(ct.c_float), ct.POINTER(ct.c_int)
    lib.fit_model.argtypes = [fp,ct.c_int,ip,ip,ct.c_int,fp]
    lib.fit_model.restype = ct.c_void_p
    lib.free_model.argtypes = [ct.c_void_p]
    lib.free_model.restype = None
    lib.failure.argtypes = []
    lib.failure.restype = ct.c_char_p
    lib.predict_model.argtypes = [ct.c_void_p,fp,ct.c_int,ct.POINTER(Result)]
    lib.rank_champion.argtypes = [ct.c_void_p,fp,ct.c_int,ct.c_int,fp,fp]
    return lib


def partition(rows):
    # Reuse development reservations when available, including their backups.
    groups = {t.group for t in rows}
    signers = sorted({t.who for t in rows})
    regime = "pool" if len(signers)>1 else "own"
    held = set()
    for signer in signers:
        available = sorted(g for g in groups if g[0]==signer)
        for primary,backup in (*CALIBRATION,*EXTRA):
            if primary[0]==signer and (primary in groups or backup in groups):
                held.add(primary if primary in groups else backup)
        if not any(g in held for g in available) and len(available)>1:
            held.add(available[0])
    refs = tuple(r for r in rows if r.group not in held)
    taught = {r.word for r in refs}
    reserved = tuple(r for r in rows if r.group in held and r.word in taught)
    if len({t.group for t in refs})<4 or len(taught)<8 or not reserved:
        raise ValueError("More labeled words and separate calibration sessions are needed.")
    return regime, refs, reserved


class Enrollment:
    def __init__(self, rows, vectors):
        self.regime, refs, cal = partition(rows)
        self.count = len(rows)
        self.cal_count = len(cal)
        # Obtain genuinely held-out scores. The deployment refit then uses
        # all eligible recordings, including these reserved examples.
        with Champion(refs,vectors,library()) as calibration:
            scores = [calibration.score(vectors[r.index])[1] for r in cal]
        self.model = Champion(rows,vectors,library())
        self.threshold = self.model.limit(self.regime,scores)

    def close(self):
        self.model.__exit__()

    def predict(self, vector):
        model = self.model
        n = len(model.words)
        probs, score = (ct.c_float*n)(), ct.c_float()
        if model.lib.rank_champion(model.ptr,vector,MODE,n,probs,ct.byref(score)):
            raise ValueError(model.lib.failure().decode())
        if not math.isfinite(score.value) or not math.isclose(sum(probs),1,abs_tol=1e-5):
            raise ValueError("Invalid classifier output")
        top = sorted(range(n), key=lambda i:-probs[i])[:5]
        return dict(predicted_word=model.words[top[0]],
                    top5=[dict(word=model.words[i],probability=probs[i]) for i in top],
                    accepted=score.value<=self.threshold, score=score.value,
                    threshold=self.threshold,policy=POLICY[self.regime],
                    gallery_size=self.count,calibration_size=self.cal_count)


class Recorder:
    """Serialize cache replacement and inference, independently of recording I/O."""
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.lock = threading.Lock()
        self.files = {}
        self.models = OrderedDict()

    def pairs(self):
        # DirEntry reuses Windows directory metadata instead of resolving
        # and opening 1,028 paths on every warm prediction.
        def regular(entry):
            s = entry.stat(follow_symlinks=False)
            return not (stat.S_ISLNK(s.st_mode) or
                        getattr(s,"st_file_attributes",0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)
        with os.scandir(self.root) as dirs:
            for folder in sorted(dirs,key=lambda d:d.name):
                if not folder.is_dir(follow_symlinks=False) or not regular(folder):
                    continue
                with os.scandir(folder.path) as contents:
                    files = {e.name:e for e in contents if e.is_file(follow_symlinks=False)}
                for name in sorted(files):
                    if name.endswith(".csv"):
                        pair = files[name], files.get(name[:-4]+".json")
                        if all(e and regular(e) for e in pair):
                            yield Path(pair[0].path), tuple((e.stat().st_mtime_ns,e.stat().st_size)
                                                           for e in pair)

    def scan(self):
        current = {}
        skipped = 0
        for path,stamp in self.pairs():
            js = path.with_suffix(".json")
            key = path.relative_to(self.root).with_suffix("").as_posix()
            try:
                if key in self.files and self.files[key][0]==stamp:
                    current[key] = self.files[key]
                    continue
                raw, metadata = path.read_bytes(), js.read_bytes()
                meta = json.loads(metadata)
                if not isinstance(meta,dict) or meta.get("word")!=path.parent.name or not all(
                        isinstance(meta.get(k),str) and meta[k] for k in ("who","cal_time")):
                    raise ValueError("Missing or inconsistent recording metadata")
                t = Take(-1,key,meta["who"],meta["cal_time"],meta["word"],
                         hashlib.sha256(raw.replace(b"\r\n",b"\n")).hexdigest(),
                         hashlib.sha256(metadata).hexdigest())
                signal = decode(raw,meta)
                vector = BASE.vector(signal)
                if any(not math.isfinite(x) or abs(x)>1e6 for x in vector):
                    raise ValueError("Invalid signal")
                current[key] = (stamp,t,vector)
            except (OSError,ValueError,TypeError,KeyError,ArithmeticError,IndexError):
                skipped += 1
        self.files = current
        return skipped

    def enroll(self, exclude=None):
        # Exclude the entire query wearing, plus byte-identical copies
        # even if relabeled. Use the eligible snapshot as the cache key.
        eligible = [(r,v) for _,r,v in self.files.values() if exclude is None or
                    (r.group!=exclude.group and r.csv_sha256!=exclude.csv_sha256)]
        key = tuple(r for r,v in eligible)
        if key in self.models:
            self.models.move_to_end(key)
            return self.models[key], True
        rows = tuple(replace(t,index=i) for i,t in enumerate(key))
        model = Enrollment(rows,[v for r,v in eligible])
        self.models[key] = model
        if len(self.models)>5:
            self.models.popitem(last=False)[1].close()
        return model, False

    def warm(self):
        with self.lock:
            library()
            self.scan()
            self.enroll()

    def classify(self, word, name):
        with self.lock:
            start = perf_counter()
            skipped = self.scan()
            key = word+"/"+name[:-4]
            if key not in self.files:
                if not (self.root/word/name).is_file():
                    raise FileNotFoundError("Take not found")
                raise ValueError("Invalid recording or missing calibration")
            _,query,vector = self.files[key]
            model,hit = self.enroll(query)
            begin = perf_counter()
            result = model.predict(vector)
            end = perf_counter()
            result.update(inference_ms=round((end-begin)*1000,3),total_ms=round((end-start)*1000,3),
                          cache_hit=hit,skipped=skipped,excluded_wearing=True)
            return result

    def close(self):
        with self.lock:
            for m in self.models.values():
                m.close()
            self.models.clear()
