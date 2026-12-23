"""Common input for every model: X [take, 100, 17] = 5 fingers, 9 rotation-matrix entries, 3 room acceleration, scaled so that
squared Euclidean distance between frames == today's DTW frame cost."""
from base import *
from numba import njit, prange
WF, WR, WA = 1., 1., .5
def rmat(q):
    w, x, y_, z = np.moveaxis(q, -1, 0)
    return np.stack([1-2*(y_*y_+z*z), 2*(x*y_-w*z), 2*(x*z+w*y_), 2*(x*y_+w*z), 1-2*(x*x+z*z), 2*(y_*z-w*x), 2*(x*z-w*y_), 2*(y_*z+w*x), 1-2*(x*x+y_*y_)], -1)
FLEX = {"cut": lambda p, s, e: np.clip((p["vo"]-p["v"])/(p["vo"]-p["vc"]), -.5, 2),
        "01": lambda p, s, e: np.clip((p["vo"]-p["v"])/(p["vo"]-p["vc"]), 0, 1),
        "own": lambda p, s, e: (p["v"].max(0)-p["v"])/(np.ptp(p["v"], 0)+.03),
        "mean": lambda p, s, e: -(p["v"]-p["v"][s:e].mean(0))/.12}
def tox(p, flex="01"):
    s, e = p["s"], p["e"]; u = FLEX[flex](p, s, e)[s:e]; r = p["rot"][s:e]
    q = rs(r); q /= np.linalg.norm(q, axis=1, keepdims=True); T = WF + WR + WA
    return np.hstack([rs(u) * math.sqrt(WF/5/T), rmat(q) * math.sqrt(WR/8/T), rs(p["room"][s:e]) * math.sqrt(WA/3/T)])
CH = {"all": slice(0, 17), "fingers": slice(0, 5)}

def corrupt(p, rg):
    p = dict(p); n = p["n"]; v = p["v"].copy()
    p["vo"] = p["vo"] + rg.normal(0, .025, 5); p["vc"] = np.minimum(p["vc"] + rg.normal(0, .025, 5), p["vo"] - .04)
    for _ in range(rg.integers(0, 3)):                                  # middle finger contact dips
        a = rg.integers(0, n); v[a:a + int(rg.uniform(.2, .3) * p["rate"]), 2] -= rg.uniform(.02, .10)
    ax = rg.normal(size=3); ax /= np.linalg.norm(ax); th = abs(rg.normal(0, math.radians(8)))    # hand lay differently on the table
    tw = np.r_[math.cos(th/2), math.sin(th/2)*ax]; rot = ml.qmul(p["rot"], tw)
    s, e = p["s"], p["e"]                                                # uneven speed
    k = np.cumsum(np.r_[0, rg.uniform(.6, 1.4, 5)]); k = k / k[-1]; m = int((e - s) * rg.uniform(.85, 1.15))
    g = np.interp(np.interp(np.linspace(0, 1, m), np.linspace(0, 1, 6), k), np.linspace(0, 1, e - s), np.arange(s, e))
    f = lambda x: np.stack([np.interp(g, np.arange(n), x[:, c]) for c in range(x.shape[1])], 1)
    v, rot, room = f(v), f(rot), f(p["room"]); rot /= np.linalg.norm(rot, axis=1, keepdims=True)
    p.update(v=v, rot=rot, room=room, n=m, s=0, e=m, dur=m / p["rate"]); return p
class B:                                                                 # a batch of takes
    def __init__(s, ps, yy, flex="01", ch="all", raw=None): s.ps, s.y = ps, np.asarray(yy); s.X = np.array([tox(p, flex) for p in ps])[:, :, CH[ch]] if raw is None else raw; s.dur = np.array([p["dur"] for p in ps])
_rg = np.random.default_rng(7); NC = 8
PC = [[corrupt(P[i], _rg) for _ in range(NC)] for i in range(len(P))]
def tracks(flex="01"):
    T = {}
    for name, ch, hard in (("all", "all", 0), ("fingers", "fingers", 0), ("errors", "all", 1)):
        T[name] = [(B([P[i] for i in tr], y[tr], flex, ch), B([p for i in te for p in (PC[i] if hard else [P[i]])], np.repeat(y[te], NC if hard else 1), flex, ch)) for tr, te in FOLDS]
    return T
TR = {f: tracks(f) for f in ("01", "own")}
NW = len(words)
def byword(D, ytr):                                                      # distance test x train -> scores
    S = np.full((len(D), NW), -np.inf)
    for c in np.unique(ytr): S[:, c] = -np.log(np.maximum(D[:, ytr == c].min(1), 1e-12))
    return S
def met(S, Y):
    ok = S.argmax(1) == Y; p5 = []
    for i in range(len(S)):
        o = np.delete(S[i], Y[i]); o = o[np.isfinite(o)]; p5.append(norm.cdf((S[i, Y[i]] - o.mean()) / (o.std(ddof=1) + 1e-12)) ** 49)
    return ok.mean(), np.mean(p5), ok
OUT = {}
def run(fam, name, m, flex=("01", "own")):
    row = []; OUT[name] = {"fam": fam}
    for fx in flex:
        for t in ("all", "fingers", "errors"):
            try: S = np.concatenate([m(a, b) for a, b in TR[fx][t]]); Y = np.concatenate([b.y for _, b in TR[fx][t]]); a, p, ok = met(S, Y)
            except Exception as ex: row.append("  err " + str(ex)[:30]); continue
            OUT[name][fx, t] = (a, p, S); row.append(f"{ok.sum():3d} {p*100:3.0f}" if t != "errors" else f"{a*100:3.0f}% {p*100:3.0f}")
    print(f"{fam:10} {name:40} " + " | ".join(row), flush=True)
def head(): print(" "*52 + "flex cut to 0..1: all /38, fingers /38, errors  ||  flex own range: same\n" + " "*52 + "(second number = projected % at 50 words)")

@njit(parallel=True, cache=True)
def costs(A, Bm):
    n, L, c = A.shape; m = Bm.shape[0]; L2 = Bm.shape[1]; o = np.empty((n * m, L, L2))
    for k in prange(n * m):
        a, b = A[k // m], Bm[k % m]
        for i in range(L):
            for j in range(L2):
                s = 0.
                for z in range(c): d = a[i, z] - b[j, z]; s += d * d
                o[k, i, j] = s
    return o
def cost(te, tr, f=lambda x: x): return costs(np.ascontiguousarray(f(te.X)), np.ascontiguousarray(f(tr.X)))
def shp(d, te, tr): return d.reshape(len(te.X), len(tr.X))
def dtw(C, rad=15, pen=0., mul=1.): return warp(C, rad, pen, mul)
def vec(f, metric="cos", std=True):                                       # fixed-length description + nearest template
    def m(tr, te):
        a, b = f(tr), f(te)
        if std: mu, sd = a.mean(0), a.std(0); sd = sd + .1 * np.median(sd) + 1e-9; a, b = (a - mu) / sd, (b - mu) / sd
        if metric == "cos":
            a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9); b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-9)
        return byword(((b[:, None] - a[None]) ** 2).sum(-1), tr.y)
    return m
