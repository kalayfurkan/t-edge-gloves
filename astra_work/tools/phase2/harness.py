"""Phase 2 uses the frozen Phase 1B roles and its development allowlist."""
import csv
import ctypes as ct
import hashlib
import io
import json
import math
import os
import subprocess
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "build" / "phase2"
sys.path.insert(0, str(HERE.parent / "phase1"))
from protocols import development, allowed_takes
from signals import load_signal
from study_folds import study_folds, REGIMES
from study_match import GRID, Vector

BASE = next(m for m in GRID if m.name=="DBA-Scale")
METHODS = ("DBA-Scale", "Rocket", "Interval", "Judge", "Fuse-R", "Fuse-I",
           "Fusion", "Hybrid", "Verify-A", "Verify-R", "Verify", "Verify-J", "Neighbor", "Neighbor-J",
           "Verify-Q")
AUDIT = ("beta_dba","beta_rocket","beta_interval","nll_dba","nll_rocket",
         "nll_interval","chosen","inner_known","pairs")


def digest(data):
    return hashlib.sha256(data.replace(b"\r\n",b"\n")).hexdigest()


def table(rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf,list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode("utf8")


def save(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/name).write_bytes(table(rows))


def inventory():
    frozen = json.loads((ROOT/"docs/PHASE1_BASELINE.json").read_text("utf8"))
    for name, sha in frozen["files"].items():
        if digest((ROOT/name).read_bytes()) != sha:
            raise ValueError(f"Frozen input changed: {name}")
    dev=development()
    folds=study_folds(dev)
    records=[dict(fold=i, regime=f.protocol, unknown=" ".join(sorted(f.unknown)),
                  **{role:" ".join(str(t.index) for t in getattr(f,role))
                     for role in ("gallery","calibration","queries")})
             for i,f in enumerate(folds)]
    if len(folds)!=frozen["folds"] or digest(table(records))!=frozen["folds_sha256"]:
        raise ValueError("Outer assignments differ from frozen Phase 1B")
    return dev, folds, records


def guard(f):
    parts=(f.gallery,f.calibration,f.queries)
    groups=set()
    for part in parts:
        current={r.group for r in part}
        if groups & current or not set(part)<=allowed_takes() or len(set(part))!=len(part):
            raise ValueError("Overlapping or unapproved outer samples")
        groups.update(current)
    target=f.queries[0].who
    if any(r.word in f.unknown for r in f.gallery+f.calibration):
        raise ValueError("Untaught class exposed to model or threshold")
    if f.protocol in ("cross0","xsrc") and any(t.who==target for t in f.gallery+f.calibration):
        raise ValueError("Zero-shot target leakage")
    if f.protocol=="xtgt" and any(t.who==target for t in f.gallery):
        raise ValueError("Target in source gallery")
    if (f.protocol in REGIMES) != bool(f.calibration):
        raise ValueError("Calibration role mismatch")


def inner_roles(rows):
    """0 omitted, 1 inner fit, 2 inner query. Greedy balance uses gallery counts only."""
    sizes=Counter(r.group for r in rows)
    loads=[0]*4
    partition={}
    for group in sorted(sizes,key=lambda g:(-sizes[g],g)):
        j=loads.index(min(loads))
        partition[group]=j
        loads[j]+=sizes[group]
    words=sorted({r.word for r in rows})
    blocks={w:i%4 for i,w in enumerate(words)}
    roles=[]
    for j in range(4):
        role=[2 if partition[t.group]==j else int(blocks[t.word]!=j) for t in rows]
        refs=[t for t,k in zip(rows,role) if k==1]
        queries=[t for t,k in zip(rows,role) if k==2]
        if (not refs or not queries or {r.group for r in refs} & {r.group for r in queries}
                or any(blocks[r.word]==j for r in refs)):
            raise ValueError("Invalid inner split")
        roles.append(role)
    return roles


class Result(ct.Structure):
    _fields_=[("label",ct.c_int),("score",ct.c_float)]


@lru_cache(maxsize=1)
def engine():
    OUT.mkdir(parents=True, exist_ok=True)
    win=sys.platform=="win32"
    path=OUT/(f"models-{os.getpid()}.dll" if win else "models.so")
    flags=["-static"] if win else ["-fPIC"]
    subprocess.run([os.environ.get("CXX","g++"),"-std=c++17","-O3","-ffp-contract=off",
                    "-Wall","-Wextra","-shared",*flags,str(HERE/"engine.cpp"),"-o",str(path)],check=True)
    lib=ct.CDLL(str(path))
    if lib.method_count()!=len(METHODS):
        raise ValueError("Mismatched native result layout")
    fp,ip=ct.POINTER(ct.c_float),ct.POINTER(ct.c_int)
    lib.fit_model.argtypes=[fp,ct.c_int,ip,ip,fp]
    lib.fit_model.restype=ct.c_void_p
    lib.predict_model.argtypes=[ct.c_void_p,fp,ct.c_int,ct.POINTER(Result),ip]
    lib.predict_model.restype=ct.c_int
    lib.failure.argtypes=[]
    lib.failure.restype=ct.c_char_p
    lib.free_model.argtypes=[ct.c_void_p]
    lib.free_model.restype=None
    return lib


class Fit:
    """The native fit ABI has no access to outer queries, calibration or their labels."""
    def __init__(self,fold,vectors):
        guard(fold)
        rows=fold.gallery
        self.words=sorted({r.word for r in rows})
        groups=sorted({r.group for r in rows})
        self.roles=inner_roles(rows)
        meta=([self.words.index(t.word) for t in rows]+[int(t.who=="furkan") for t in rows]
              +[groups.index(t.group) for t in rows]+[t.index for t in rows])
        n=len(rows)
        data=(Vector*n)(*(vectors[t.index] for t in rows))
        audit=(ct.c_float*len(AUDIT))()
        self.lib=engine()
        self.ptr=self.lib.fit_model(data[0],n,(ct.c_int*(4*n))(*meta),
                                    (ct.c_int*(4*n))(*sum(self.roles,[])),audit)
        if not self.ptr:
            raise ValueError(self.lib.failure().decode())
        self.info=dict(zip(AUDIT,audit))

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.lib.free_model(self.ptr)
        self.ptr=None

    def predict(self,vector,mode=-1):
        if not self.ptr or not -1<=mode<len(METHODS):
            raise ValueError("Invalid inference request")
        out=(Result*(len(METHODS) if mode==-1 else 1))()
        top=(ct.c_int*5)()
        if self.lib.predict_model(self.ptr,vector,mode,out,top):
            raise ValueError(self.lib.failure().decode())
        if any(not math.isfinite(r.score) or not 0<=r.label<len(self.words) for r in out):
            raise ValueError("Invalid model output")
        return [(self.words[r.label],r.score) for r in out], [self.words[i] for i in top] if mode<0 else []
