"""Fit only gallery examples and write role-separated scores for threshold ablations."""
import ctypes as ct
import math
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"phase2"))
from harness import (BASE, ROOT, Result, Vector, guard, inner_roles, inventory,
                     load_signal, table)
from study import gallery_groups

OUT=ROOT/"build/phase2b"
NAMES=("Full","Compact","Size","Relative","FullRel","Sim","Ratio")
METHODS=tuple(name+suffix for suffix in ("32","16") for name in NAMES)
AUDIT=("beta_dba","beta_rocket","inner_known","extra","prototypes","full16","small16","full32","small32")
AUDIT+=tuple(m+str(k) for m in NAMES for k in (90,95,99))


def save(name,rows):
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/name).write_bytes(table(rows))


def roles_for(rows):
    roles=inner_roles(rows)
    # Simulate transfer in both directions in mixed open galleries only.
    words=sorted({t.word for t in rows})
    if len(words)==40 and len({r.who for r in rows})==2:
        for j,target in enumerate(("fuat","furkan")):
            omitted=set(words[j::4])
            roles.append([2 if t.who==target else int(t.word not in omitted) for t in rows])
    return roles


@lru_cache(maxsize=1)
def engine():
    OUT.mkdir(parents=True,exist_ok=True)
    win=sys.platform=="win32"
    path=OUT/(f"models-{os.getpid()}"+(".dll" if win else ".so"))
    subprocess.run([os.environ.get("CXX","g++"),"-std=c++17","-O3","-ffp-contract=off",
                    "-Wall","-Wextra","-shared","-static" if win else "-fPIC",
                    str(HERE/"engine.cpp"),"-o",str(path)],check=True)
    lib=ct.CDLL(str(path))
    fp,ip=ct.POINTER(ct.c_float),ct.POINTER(ct.c_int)
    lib.fit_model.argtypes=[fp,ct.c_int,ip,ip,ct.c_int,fp]
    lib.fit_model.restype=ct.c_void_p
    lib.predict_model.argtypes=[ct.c_void_p,fp,ct.c_int,ct.POINTER(Result)]
    lib.predict_model.restype=ct.c_int
    lib.failure.argtypes=[]
    lib.failure.restype=ct.c_char_p
    lib.free_model.argtypes=[ct.c_void_p]
    lib.free_model.restype=None
    return lib


class Fit:
    def __init__(self,fold,vectors):
        guard(fold)
        rows=fold.gallery
        self.words=sorted({r.word for r in rows})
        groups=sorted({r.group for r in rows})
        self.roles=roles_for(rows)
        meta=([self.words.index(t.word) for t in rows]+[int(t.who=="furkan") for t in rows]
              +[groups.index(t.group) for t in rows]+[t.index for t in rows])
        n=len(rows)
        data=(Vector*n)(*(vectors[t.index] for t in rows))
        audit=(ct.c_float*len(AUDIT))()
        self.lib=engine()
        roles=sum(self.roles,[])
        self.ptr=self.lib.fit_model(data[0],n,(ct.c_int*len(meta))(*meta),
                                    (ct.c_int*len(roles))(*roles),len(self.roles),audit)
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
        if self.lib.predict_model(self.ptr,vector,mode,out):
            raise ValueError(self.lib.failure().decode())
        if any(not math.isfinite(r.score) or not 0<=r.label<len(self.words) for r in out):
            raise ValueError("Invalid model output")
        return [(self.words[r.label],r.score) for r in out]


def evaluate(job,vectors):
    number,cases=job
    fold=cases[0][1]
    for _,f in cases:
        guard(f)
        if f.gallery!=fold.gallery:
            raise ValueError("Different galleries cannot reuse a fit")
    rows,inner=[],[]
    with Fit(fold,vectors) as model:
        info=dict(fit=number,gallery=len(fold.gallery),words=len(model.words),**model.info)
        for part,roles in enumerate(model.roles):
            inner.append(dict(fit=number,part=part,
                         **{name:" ".join(str(t.index) for k,t in zip(roles,fold.gallery) if k==role)
                            for role,name in enumerate(("excluded","train","query"))}))
        cache={}
        for no,f in cases:
            for role,takes in (("cal",f.calibration),("query",f.queries)):
                for t in takes:
                    if t.index not in cache:
                        cache[t.index]=model.predict(vectors[t.index])
                    p=cache[t.index]
                    if any(y!=p[i//len(NAMES)*len(NAMES)][0] for i,(y,s) in enumerate(p)):
                        raise ValueError("Verifier changed identification")
                    rows.append(dict(fit=number,fold=no,role=role,index=t.index,
                        pred32=p[0][0],pred16=p[-1][0],**dict(zip(METHODS,[s for y,s in p]))))
    return rows,inner,info


def main():
    dev,folds,records=inventory()
    groups=list(gallery_groups(folds))
    print(f"Verified {len(folds)} folds, {len(groups)} galleries",flush=True)
    save("folds.csv",records)
    engine()
    vectors=[BASE.vector(load_signal(t)) for t in dev]
    rows,inner,models=[],[],[]
    with ThreadPoolExecutor(max_workers=4) as workers:
        for i,(scores,nested,meta) in enumerate(workers.map(lambda x:evaluate(x,vectors),enumerate(groups))):
            rows.extend(scores)
            inner.extend(nested)
            models.append(meta)
            if i%25==0:
                print(f"Fitted {i+1}/{len(groups)}",flush=True)
    save("fits.csv",models)
    save("inner.csv",inner)
    save("scores.csv",rows)
    print("Saved",len(rows),"score vectors to",OUT)


if __name__=="__main__":
    main()
