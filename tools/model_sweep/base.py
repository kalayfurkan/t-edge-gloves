"""Loads rounds 1 and 2 (22-23 December 2026, Fuat, 20 words), prepares each take and holds the round-against-round test.
Round 3 is kept apart as the exam. Results: docs/model ideas.md. Needs numpy, scipy, numba, scikit-learn.

Order: run_lineup, run_families (~10 min), run_learned (~7 min), combine (needs those three), exam, word_pairs."""
import sys, math, pathlib, re, warnings
import numpy as np
from numba import njit, prange
from scipy.stats import norm
warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import dtw_core as dc, model_lab as ml
N = 100
ALL = [dc.load_take(f, word=f.parent.name) for f in sorted((ROOT / "recordings").glob("*/*.csv")) if f.stem[-15:] < "20261223_02"]; ALL.sort(key=lambda t: (t.word, t.stamp)); cal = lambda t: t.meta["cal_time"]
takes = [t for t in ALL if cal(t) < "2026-12-22T21:42"]                 # rounds 1 + 2, used for exploring
round3 = [t for t in ALL if cal(t).startswith("2026-12-22T22:02:11")]    # the exam
word = np.array([t.word for t in takes]); stamp = np.array([t.stamp for t in takes])
rnd = np.where(stamp < "20261222_235959", 1, 2)          # evening = round 1, after midnight = round 2
words = np.unique(word); W = {w: i for i, w in enumerate(words)}
y = np.array([W[w] for w in word])

def rs(x, n=N): 
    m = len(x); step = (m - 1) / (n - 1)
    w = np.maximum(0, 1 - np.abs(np.arange(n)[:, None] * step - np.arange(m)[None]) / max(1.0, step))
    w[0] = 0; w[0, 0] = 1; w[-1] = 0; w[-1, -1] = 1
    return (w / w.sum(1, keepdims=True)) @ x

def rotvec(q):
    q = q * np.where(q[..., :1] < 0, -1, 1); s = np.linalg.norm(q[..., 1:], axis=-1, keepdims=True)
    a = 2 * np.arctan2(s, q[..., :1]); return np.where(s > 1e-9, q[..., 1:] / np.maximum(s, 1e-9) * a, 2 * q[..., 1:])

def prep(t, zero=False):
    n = len(t.t); rate = (n - 1) / t.t[-1]; k0 = max(3, min(n // 4, round(.1 * rate)))
    nm = max(1, round(.17 * rate))
    v = np.stack([dc.centred_median([r[f] for r in t.v], nm) for f in range(5)], 1)
    vo, vc = np.array(t.v_open), np.array(t.v_closed)
    u = np.clip((vo - v) / (vo - vc), -.5, 2.)
    q, acc = np.array(t.q), np.array(t.acc) / dc.G
    f = ml.qrot(q[:k0], [1., 0, 0]).sum(0); psi = math.atan2(f[1], f[0])
    qa = ml.qmul([math.cos(-psi / 2), 0, 0, math.sin(-psi / 2)], q)
    r = qa[:k0] * np.sign(qa[:k0] @ qa[0])[:, None]; r = r.mean(0) / np.linalg.norm(r.mean(0))
    rot, room = ml.qmul(qa, ml.qconj(r)), ml.qrot(qa, acc)
    for i in range(1, n):
        if rot[i] @ rot[i - 1] < 0: rot[i] *= -1
        if qa[i] @ qa[i - 1] < 0: qa[i] *= -1
    g = ml.qrot(ml.qconj(q), [0, 0, -1.])
    dq = ml.qmul(ml.qconj(q[:-6]), q[6:]); gy = rotvec(dq) * rate / 6; gy = np.vstack([gy[:1].repeat(3, 0), gy, gy[-1:].repeat(3, 0)])
    s, e = dc._trim_range(u.tolist(), g.tolist(), acc.tolist(), rate)
    if zero: u = u - np.median(u[:max(k0, s)], 0)
    return dict(n=n, rate=rate, s=s, e=e, u=u, rot=rot, qa=qa, g=g, room=room, acc=acc, gy=gy, dur=(e - s) / rate, v=v, vo=vo, vc=vc, rest=np.median(u[:max(k0, s)], 0))

P = [prep(t) for t in takes]
def R(key, s=None, e=None): 
    out = []
    for p in P:
        x = rs(p[key][p["s"]:p["e"]]); 
        if key in ("rot", "qa"): x /= np.linalg.norm(x, axis=1, keepdims=True)
        out.append(x)
    return np.array(out)
U, ROT, QA, G_, ROOM, ACC, GY = (R(k) for k in ("u", "rot", "qa", "g", "room", "acc", "gy"))
DUR = np.array([p["dur"] for p in P]); RV = rotvec(ROT)

FOLDS = [(np.where(rnd == a)[0], np.where((rnd == b) & np.isin(word, word[rnd == a]))[0]) for a, b in ((1, 2), (2, 1))]
YT = np.concatenate([y[te] for _, te in FOLDS]); TI = np.concatenate([te for _, te in FOLDS])

def scoreD(D):               # full take x take distance -> list of score matrices
    out = []
    for tr, te in FOLDS:
        s = np.full((len(te), len(words)), -np.inf)
        for c in range(len(words)):
            t = tr[y[tr] == c]
            if len(t): s[:, c] = -np.log(np.maximum(D[np.ix_(te, t)].min(1), 1e-12))
        out.append(s)
    return np.concatenate(out)

def metrics(S):
    ok = S.argmax(1) == YT; z = []; p50 = []
    for i in range(len(S)):
        o = np.delete(S[i], YT[i]); o = o[np.isfinite(o)]
        z.append((S[i, YT[i]] - o.mean()) / (o.std(ddof=1) + 1e-12)); p50.append(norm.cdf(z[-1]) ** 49)
    return int(ok.sum()), float(np.mean(p50)), ok
RES = {}
def rep(name, S, fam=""):
    k, p, ok = metrics(S); RES[name] = (S, fam)
    bad = [f"{words[YT[i]]}>{words[S[i].argmax()]}({'12' if i < len(FOLDS[0][1]) else '21'})" for i in np.where(~ok)[0]]
    print(f"{name:52}{k:3}/{len(YT)}  p50={p*100:5.1f}  {', '.join(bad[:7])}{' ...' if len(bad)>7 else ''}", flush=True)

@njit(parallel=True, cache=True)
def warp(C, rad, pen, mul):
    n, N1, N2 = C.shape; out = np.empty(n)
    for k in prange(n):
        prev = np.full(N2 + 1, np.inf); prev[0] = 0
        for i in range(1, N1 + 1):
            cur = np.full(N2 + 1, np.inf)
            for j in range(max(1, i - rad), min(N2, i + rad) + 1):
                c = C[k, i - 1, j - 1]
                cur[j] = min(prev[j - 1] + c, prev[j] + c * mul + pen, cur[j - 1] + c * mul + pen)
            prev = cur
        out[k] = prev[N2] / N1
    return out
I, J = np.triu_indices(len(takes), 1)
def full(d): D = np.zeros((len(takes),) * 2); D[I, J] = D[J, I] = d; return D
def sq(x, idx=None):
    a, b = x[I], x[J]; return ((a[:, :, None] - b[:, None]) ** 2).mean(-1)
def rotc(r): d = np.einsum("pik,pjk->pij", r[I], r[J]); return 1 - np.minimum(1, d * d)
