"""Astra Fuse-R ("Fuse-R int16 + Relative16"): averaged templates compared with DTW + 384 random filters with a linear classifier. See notes.md.
The model itself is C++: engine/ holds unchanged copies from astra_work/tools. This file is astra_work/tools/phase3/runtime.py (Champion) and
team_benchmark.py (rank_fuse) without the parts that only belong to Astra's own tests. It needs the C++ compiler g++; the engine is compiled once."""
import ctypes as ct
import hashlib
import os
import pathlib
import subprocess
import sys
from collections import Counter

import numpy as np

NAME = "Astra Fuse-R"
CLEANED = "astra"                                               # folder in models/cleaned

HERE = pathlib.Path(__file__).resolve().parent
MODE = 10                                                        # "Relative16" in the engine's list of variants
AUDIT = 30                                                       # numbers the engine reports about the training


class Result(ct.Structure):
    _fields_ = [("label", ct.c_int), ("score", ct.c_float)]


def library():
    """The engine, compiled when it is not there yet or was changed."""
    code = b"".join(f.read_bytes().replace(b"\r\n", b"\n") for f in sorted((HERE / "engine").rglob("*.?pp")))
    win = sys.platform == "win32"
    file = HERE / "build" / (hashlib.sha256(code).hexdigest()[:16] + (".dll" if win else ".so"))
    if not file.exists():
        file.parent.mkdir(exist_ok=True)
        part = file.with_suffix(f".{os.getpid()}.tmp")
        try:
            subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-O3", "-ffp-contract=off", "-shared", "-static" if win else "-fPIC",
                            str(HERE / "engine" / "phase3" / "ranking.cpp"), "-o", str(part)], check=True)
        except FileNotFoundError:
            raise RuntimeError("this model needs the C++ compiler g++ (C++17)") from None
        part.replace(file)
    lib = ct.CDLL(str(file))
    fp, ip = ct.POINTER(ct.c_float), ct.POINTER(ct.c_int)
    lib.fit_model.argtypes, lib.fit_model.restype = [fp, ct.c_int, ip, ip, ct.c_int, fp], ct.c_void_p
    lib.failure.argtypes, lib.failure.restype = [], ct.c_char_p
    lib.predict_model.argtypes = [ct.c_void_p, fp, ct.c_int, ct.POINTER(Result)]
    lib.rank_champion.argtypes = [ct.c_void_p, fp, ct.c_int, ct.c_int, fp, fp]
    return lib


def inner_roles(words, groups):
    """Four inner tests on the training recordings, from which the engine learns how to mix its two halves.
    0 omitted, 1 inner fit, 2 inner query. Greedy balance uses gallery counts only."""
    sizes = Counter(groups)
    loads = [0]*4
    partition = {}
    for group in sorted(sizes, key=lambda g: (-sizes[g], g)):
        j = loads.index(min(loads))
        partition[group] = j
        loads[j] += sizes[group]
    blocks = {w: i % 4 for i, w in enumerate(sorted(set(words)))}
    roles = []
    for j in range(4):
        role = [2 if partition[g] == j else int(blocks[w] != j) for w, g in zip(words, groups)]
        if 1 not in role or 2 not in role:
            raise ValueError("Astra's model needs recordings from at least four wearings and of at least four words")
        roles.append(role)
    return roles


def floats(x):
    return np.ascontiguousarray(x, np.float32).ctypes.data_as(ct.POINTER(ct.c_float))


def train(r):
    """r: the cleaned training recordings, one row per recording, with word, who, cal_time and stamp."""
    order = np.lexsort((r["stamp"], r["who"], r["word"]))        # the order Astra's scripts use
    x, word, who, cal_time = np.ascontiguousarray(r["x"][order]), *(r[k][order].tolist() for k in ("word", "who", "cal_time"))
    group = list(zip(who, cal_time))                              # one wearing of one person
    words, signers, groups = sorted(set(word)), sorted(set(who)), sorted(set(group))
    about = [words.index(w) for w in word] + [signers.index(p) for p in who] + [groups.index(g) for g in group] + list(range(len(x)))
    roles = sum(inner_roles(word, group), [])
    lib = library()
    ptr = lib.fit_model(floats(x), len(x), (ct.c_int*len(about))(*about), (ct.c_int*len(roles))(*roles), 4, (ct.c_float*AUDIT)())
    if not ptr:
        raise ValueError(lib.failure().decode())
    return words, lib, ptr


def test(model, r):
    """r: the cleaned test recordings, nothing else. -> words, scores [recording, word] = probabilities; how sure it is (minus the Relative16 score,
    the number Astra uses to reject movements that are none of the words)"""
    words, lib, ptr = model
    scores, sure, n = [], [], len(words)
    for x in r["x"]:
        probs, score, best = (ct.c_float*n)(), ct.c_float(), (Result*1)()
        if lib.rank_champion(ptr, floats(x), MODE, n, probs, ct.byref(score)) or lib.predict_model(ptr, floats(x), MODE, best):
            raise ValueError(lib.failure().decode())
        p = np.array(probs[:])
        if p.argmax() != best[0].label:                          # two words exactly level after rounding: the engine's answer counts
            p[best[0].label] = np.nextafter(p.max(), 2)
        scores.append(p)
        sure.append(-score.value)
    return words, np.array(scores), np.array(sure)
