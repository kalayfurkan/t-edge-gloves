"""Read-only live queries against the board's enrollment, even after new saves."""
from pathlib import Path
from time import perf_counter
import hashlib
import json
import ctypes as ct
from functools import lru_cache
import os
import subprocess
import sys

if __package__.startswith("tools."):
    from ..phase3 import live
else:
    from phase3 import live


@lru_cache(maxsize=1)
def encoder():
    # Keep rounding identical for the strict >0 Rocket tests on stationary input.
    src=Path(__file__).with_name("encoder.cpp")
    sketch=live.ROOT/"firmware/GloveRecognition"
    key=hashlib.sha256(b"".join(p.read_bytes() for p in
                       (src,sketch/"encode.h",sketch/"distance.h"))).hexdigest()[:16]
    win=sys.platform=="win32"
    path=live.ROOT/"build/phase4"/("encode-"+key+(".dll" if win else ".so"))
    if not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix(f".{os.getpid()}.tmp")
        try:
            subprocess.run([os.environ.get("CXX","g++"),"-O3","-std=c++17","-ffp-contract=off",
                            "-shared","-static" if win else "-fPIC",str(src),"-o",str(tmp)],check=True)
            if not path.exists():
                tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    fn=ct.CDLL(str(path)).encode_live
    fn.argtypes=[ct.POINTER(ct.c_int32),ct.c_int,ct.POINTER(ct.c_double),ct.POINTER(ct.c_float)]
    return fn


def deployment(rec):
    data = json.loads(Path(__file__).with_name("snapshot.json").read_text("utf8"))
    tag = data["id"]
    if getattr(rec,"edge_tag",None) != tag:
        # Retain exactly the fitted snapshot while the ordinary recorder keeps updating.
        rec.scan()
        try:
            subset = [rec.files[key] for key in data["takes"]]
        except KeyError as e:
            raise ValueError("Board enrollment file missing") from e
        fingerprint = "".join(t.take+t.csv_sha256+t.json_sha256 for _,t,_ in subset)
        if hashlib.sha256(fingerprint.encode()).hexdigest()[:16]!=tag:
            raise ValueError("Board enrollment files changed")
        rows = tuple(live.replace(t,index=i) for i,(_,t,_) in enumerate(subset))
        model = live.Enrollment(rows,[v for _,_,v in subset])
        if hasattr(rec,"edge_model"):
            rec.edge_model.close()
        rec.edge_tag,rec.edge_model = tag,model
    return tag,rec.edge_model


def classify(rec,req):
    if not isinstance(req,dict):
        raise ValueError("Expected a capture")
    rows,cal = req.get("frames"),req.get("cal")
    if not isinstance(rows,list) or not 20<=len(rows)<=512 or not isinstance(cal,list) or len(cal)!=10:
        raise ValueError("Invalid length")
    if any(type(x)!=int or not 10000<x<4096000 for x in cal):
        raise ValueError("Invalid calibration")
    last = -1
    digest = 2166136261
    for row in rows:
        if (not isinstance(row,list) or len(row)!=13 or
            any(type(x)!=int or abs(x)>5_000_000 for x in row) or
            row[0]<=last or not any(row[9:])):
            raise ValueError("Invalid sensor frame")
        last=row[0]
        for x in row:
            digest=((digest^x)*16777619)&0xffffffff
    if rows[0][0] or digest!=req.get("checksum"):
        raise ValueError("Capture mismatch. Repeat the gesture.")
    with rec.lock:
        tag,model=deployment(rec)
        if req.get("snapshot")!=tag:
            raise ValueError("Firmware and PC enrollment differ")
        encode=encoder()
        frames=(ct.c_int32*(13*len(rows)))(*(x for row in rows for x in row))
        calibration=(ct.c_double*10)(*(x/1e6 for x in cal))
        vector=(ct.c_float*448)()
        start=perf_counter()
        if not encode(frames,len(rows),calibration,vector):
            raise ValueError("Invalid frame timing or orientation")
        result=model.predict(vector)
        result.update(inference_ms=(perf_counter()-start)*1000,snapshot=tag,frames=len(rows))
        return result
